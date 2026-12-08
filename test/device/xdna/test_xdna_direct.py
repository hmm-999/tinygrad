import ctypes, json, struct, unittest
from types import SimpleNamespace
from unittest.mock import Mock
from tinygrad import Context, Tensor, dtypes
from tinygrad.codegen import to_program
from tinygrad.device import BufferStorage
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import Target
from tinygrad.renderer import TinyELF
from tinygrad.renderer.xdna_direct import direct_gemm_design, render_direct_gemm
from tinygrad.renderer.xdna_gemm import direct_gemm_eligible, gemm_layout, validate_gemm
from tinygrad.runtime.ops_xdna import XDNAAllocator, XDNAPointer, XDNAProgram
from tinygrad.uop.ops import Ops
from test.device.xdna.test_xdna_bf16 import renderer

def metadata():
  m,n,k = 3,192,576
  return {'gemm':{'shape':[m,n,k],'roles':[1,2,0],'input_dtype':'bfloat16','tile_k':192,'bases':[0,0],'strides':[[k,1],[1,k]]},
          'params':[{'buffer_size':s,'write':i==0,'scalar':False} for i,s in enumerate((m*n*4,m*k*2,n*k*2))],
          'size':gemm_layout((m,n,k),2,192)[-1],'batch':16}

class TestXDNADirect(unittest.TestCase):
  def test_qwen_projection_bands(self):
    with Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0,XDNA_DIRECT_GEMM=1):
      for m,n in ((1,6144),(3,6144),(4,2080)):
        a,w = [Tensor.empty(*s,device='XDNA',dtype=dtypes.bfloat16) for s in ((m,2048),(n,2048))]
        graph = a.float().matmul(w.float().T,dtype=dtypes.float32).schedule_linear()
        specs = [json.loads(to_program(c.body,renderer()).src[2].arg) for c in graph.src if c.op is Ops.CALL and c.body.op is Ops.SINK]
        spec, = (s for s in specs if 'gemm' in s)
        self.assertTrue(spec['direct_gemm'])
        self.assertEqual(spec['gemm']['shape'],[m,n,2048])
        spec.pop('source')
        design = spec.pop('design')
        validate_gemm(spec)
        self.assertEqual(design.count('metadata = @activation'),1)
        self.assertEqual(design.count('dma_wait'),(n+2047)//2048)
        for first in range(0,n,2048):
          count = min(64,(n-first)//32)
          self.assertIn(f'%b[0,0,0,{first*1024}][{count},32,32,32][32768,32,1024,1]',design)
          self.assertIn(f'%c[0,0,0,{first}][1,{count},{m},32][0,32,{n},1]',design)

  def test_cached_tensor_matmul_obeys_compiler_mode(self):
    with Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0):
      a,w = (Tensor.empty(*shape,device='XDNA',dtype=dtypes.bfloat16) for shape in ((3,576),(192,576)))
      graph = a.float().matmul(w.float().T,dtype=dtypes.float32).schedule_linear()
      kernels = [c.body for c in graph.src if c.op is Ops.CALL and c.body.op is Ops.SINK]
      ren = renderer()
      for enabled in (0,1,0):
        with Context(XDNA_DIRECT_GEMM=enabled):
          specs = [json.loads(to_program(k,ren).src[2].arg) for k in kernels]
        self.assertEqual([s.get('direct_gemm',False) for s in specs if 'gemm' in s],[bool(enabled)])

  def test_only_dense_supported_gemms_select_direct(self):
    meta = metadata()
    self.assertTrue(direct_gemm_eligible(meta))
    spec = json.loads(render_direct_gemm(meta))
    spec.pop('source')
    design = spec.pop('design')
    validate_gemm(spec)
    self.assertEqual(design,direct_gemm_design(spec))
    self.assertIn('aie.runtime_sequence',design)
    for change in ({'strides':[[576,1],[192,1]]},{'bases':[0,2]},{'shape':[5,192,576]},
                   {'shape':[3,191,576]},{'shape':[3,192,575]},{'k_axes':[[576,1,1]]}):
      with self.subTest(change=change):
        bad = {**spec,'gemm':{**spec['gemm'],**change}}
        self.assertFalse(direct_gemm_eligible(bad))
        with self.assertRaises(ValueError): validate_gemm(bad)
    for flag in (1,False,'yes'):
      with self.assertRaises(ValueError): validate_gemm({**spec,'direct_gemm':flag})

  def setUp(self):
    self.raw,self.alloc = Mock(),Mock()
    self.dev = SimpleNamespace(raw=self.raw,allocator=self.alloc)
    meta = {**metadata(),'direct_gemm':True}
    encoded = json.dumps(meta).encode()
    lib = b'XDNA\1'+struct.pack('<III',len(encoded),1,4)+encoded+b'p'+bytes(4)
    self.sizes = [p['buffer_size'] for p in meta['params']]
    types = (dtypes.float32,dtypes.bfloat16,dtypes.bfloat16)
    sig = tuple((None,AddrSpace.GLOBAL,dtype,(size//dtype.itemsize,)) for size,dtype in zip(self.sizes,types))
    self.prg = XDNAProgram(self.dev,TinyELF(lib,'direct',Target('XDNA'),sig))
    self.alloc.alloc.side_effect = lambda size: BufferStorage(ptr:=self.pointer(size),ptr.bo)

  def pointer(self,size):
    data = (ctypes.c_ubyte*size)()
    addr = ctypes.addressof(data)
    bo = SimpleNamespace(device=self.raw,handle=1,size=size,address=addr,data=data)
    return XDNAPointer(addr,bo,size)

  def test_views_retain_ownership_and_bounds(self):
    out,a,w = (self.pointer(s+12) for s in self.sizes)
    view = XDNAAllocator(self.dev)._offset
    args = [view(view(p,s+4,4),s,4) for p,s in zip((out,a,w),self.sizes)]
    self.prg._direct_gemm(args,False,70)
    self.raw.run.assert_called_once_with([a.bo,w.bo,out.bo],timeout_ms=70,views=[(8,s) for s in (self.sizes[1],self.sizes[2],self.sizes[0])])
    self.alloc.alloc.assert_not_called()
    with self.assertRaisesRegex(ValueError,'outside parent'): view(args[1],a.nbytes,0)
    w.bo.handle = 0
    with self.assertRaisesRegex(ValueError,'buffer view'): self.prg._direct_gemm(args,False,None)

  def test_staging_copies_current_bytes_and_only_publishes_success(self):
    out,a,w = (self.pointer(s+8) for s in self.sizes)
    args = (int(out)+4,XDNAAllocator(self.dev)._offset(a,self.sizes[1],2),w)
    for val in (0x31,0x62):
      ctypes.memset(args[1],val,self.sizes[1])
      def run(bos,timeout_ms,views):
        self.assertIs(bos[1],w.bo)
        self.assertEqual(views,[(0,s) for s in (self.sizes[1],self.sizes[2],self.sizes[0])])
        self.assertEqual(bytes(bos[0].data),bytes([val])*self.sizes[1])
        ctypes.memset(bos[2].address,val,self.sizes[0])
      self.raw.run.side_effect = run
      self.prg._direct_gemm(args,True,None)
      self.assertEqual(bytes(out.bo.data),bytes(4)+bytes([val])*self.sizes[0]+bytes(4))
    self.raw.run.side_effect = RuntimeError('submission failed')
    with self.assertRaisesRegex(RuntimeError,'submission failed'): self.prg._direct_gemm(args,False,None)
    self.assertEqual(bytes(out.bo.data),bytes(4)+b'\x62'*self.sizes[0]+bytes(4))
    self.assertEqual(self.alloc.free.call_count,6)
