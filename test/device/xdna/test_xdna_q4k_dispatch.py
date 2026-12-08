import json, re, struct, unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from tinygrad import Context, Tensor, dtypes
from tinygrad.codegen import do_to_program
from tinygrad.dtype import AddrSpace
from tinygrad.renderer import TinyELF
from tinygrad.renderer.xdna_q4k import q4k_gemv, q4k_metadata, validate_q4k
from tinygrad.renderer.xdna_q4k_design import q4k_design
from tinygrad.runtime.ops_xdna import XDNAPointer, XDNAProgram
from tinygrad.uop.ops import Ops
from test.device.xdna.test_xdna_bf16 import renderer

class TestXDNAQ4KDispatch(unittest.TestCase):
  @Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0)
  def test_tensor_program_submits_owned_buffers_in_dma_order(self):
    x = Tensor.empty(2048,device='XDNA')
    w = Tensor.empty(192,8,4736,dtype=dtypes.uint8,device='XDNA')
    y = q4k_gemv(x,w)
    self.assertEqual((y.shape,y.dtype),((6144,),dtypes.float32))
    calls = y.schedule_linear().src
    self.assertEqual(len(calls),1)
    self.assertIs(calls[0].body.op,Ops.PROGRAM)
    def compile_spec(source):
      spec = json.loads(source)
      self.assertIn('q4k_accumulate',spec.pop('source'))
      self.assertIn('aie.runtime_sequence',spec.pop('design'))
      meta = json.dumps(spec).encode()
      return b'XDNA\1'+struct.pack('<III',len(meta),1,4)+meta+b'p'+bytes(4)
    ren = renderer()
    with patch.object(ren.compiler,'compile_cached',side_effect=compile_spec):
      prg = do_to_program(calls[0].body,ren)
    self.assertEqual((prg.arg.outs,prg.arg.ins),((0,),(1,2)))
    obj = TinyELF.from_program(prg)
    dev = MagicMock()
    actual = XDNAProgram(dev,obj)
    sizes = [6144*4,2048*4,192*8*4736]
    bos = [SimpleNamespace(address=(i+1)<<24,device=dev.raw,handle=i+1,size=s+64) for i,s in enumerate(sizes)]
    out,a,weight = (XDNAPointer(b.address+64,b,s,64) for b,s in zip(bos,sizes))
    actual(out,a,weight)
    dev.raw.run.assert_called_once_with([bos[1],bos[2],bos[0]],timeout_ms=10000,views=[(64,sizes[i]) for i in (1,2,0)])
    dev.allocator.alloc.assert_not_called()
    with self.assertRaisesRegex(ValueError,'overlapping writable'):
      actual(out,out,weight)
    self.assertEqual(dev.raw.run.call_count,1)
    wrong_sig = ((None,AddrSpace.GLOBAL,dtypes.int32,(6144,)),*obj.signature[1:])
    with self.assertRaisesRegex(ValueError,'global FP32'):
      XDNAProgram(dev,TinyELF(obj.lib,obj.name,obj.target,wrong_sig))

  def test_format_bounds_and_metadata(self):
    valid = q4k_metadata(32,2048)
    validate_q4k({k:v for k,v in valid.items() if k != 'implementation'})  # Previously cached scalar executables.
    with self.assertRaisesRegex(ValueError,'implementation'): validate_q4k({**valid,'implementation':'unknown'})
    for dims in ([31,2048],[6176,2048],[2080,6144],[32,1792],[32.0,2048]):
      with self.subTest(dims=dims), self.assertRaises(ValueError): validate_q4k({**valid,'q4k_gemv':dims})
    for cores in (4,2,True,None):
      with self.subTest(cores=cores), self.assertRaises(ValueError): validate_q4k({**valid,'cores':cores})
    for field,bad in [('buffer_size',37888.0),('buffer_size',37887),('write',True),('write',0),('scalar',0)]:
      params = [*valid['params'][:2],{**valid['params'][2],field:bad}]
      with self.subTest(field=field,bad=bad), self.assertRaises(ValueError): validate_q4k({**valid,'params':params})
    with Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0):
      x = Tensor.empty(2048,device='XDNA')
      for ty,shape in [(dtypes.int8,(1,8,4736)),(dtypes.uint8,(1,8,4608)),(dtypes.uint8,(193,8,4736))]:
        with self.subTest(ty=ty,shape=shape), self.assertRaises(ValueError): q4k_gemv(x,Tensor.empty(*shape,device='XDNA',dtype=ty))
      w = Tensor.empty(4,8,4736,device='XDNA',dtype=dtypes.uint8)
      with self.assertRaisesRegex(ValueError,'implementation'): q4k_gemv(x,w,implementation='unknown')
      with self.assertRaisesRegex(ValueError,'packed tiles'): q4k_gemv(Tensor.empty(6144,device='XDNA'),w)

  @Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0)
  def test_down_program_binds_requested_implementation(self):
    x = Tensor.empty(6144,device='XDNA')
    w = Tensor.empty(64,24,4736,device='XDNA',dtype=dtypes.uint8)
    for implementation in ('scalar','vector'):
      call, = q4k_gemv(x,w,implementation=implementation).schedule_linear().src
      spec = json.loads(call.body.src[2].arg)
      self.assertEqual((spec['implementation'],spec['q4k_gemv'],spec['cores']),(implementation,[2048,6144],4))
      self.assertEqual('q4k_accumulate_scalar' in spec['source'],implementation == 'vector')

  def test_four_core_shim_splits_in_checkpoint_order(self):
    for n,k in ((128,2048),(6144,2048),(2048,6144)):
      design = q4k_design(n,k)
      self.assertEqual(design,q4k_design(n,k,4))
      self.assertEqual(design.count('aie.core('),4)
      self.assertEqual(q4k_design(n,k,1).count('aie.core('),1)
      self.assertIn('([] [0, 1184, 2368, 3552])',design)
      self.assertIn('([0, 32, 64, 96] [])',design)
      # Expand each four-dimensional shim transfer into contiguous
      # half-tiles. Core i must receive its eight depths before its next 32 rows.
      transfers = re.findall(r'dma_memcpy_nd\(%w\[0,0,0,(\d+)\]\[([\d,]+)\]\[([\d,]+)\]',design)
      self.assertEqual(len(transfers),n//128)
      for row,(offset,sizes,strides) in enumerate(transfers):
        chunks,cores,parts,words = map(int,sizes.split(','))
        sk,sn,sh,sw = map(int,strides.split(','))
        self.assertEqual((chunks,cores,parts,words,sw),(k//256,4,2,592,1))
        for core in range(cores):
          for q in range(chunks):
            base = ((row*cores + core)*chunks + q)*1184
            self.assertEqual([int(offset)+q*sk+core*sn+h*sh for h in range(parts)], [base,base+words])
    self.assertEqual(q4k_design(96,2048),q4k_design(96,2048,1))

if __name__ == '__main__': unittest.main()
