import ctypes, json, struct, unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from tinygrad import Context, Tensor, UOp, dtypes, getenv
from tinygrad.codegen import do_to_program
from tinygrad.device import BufferStorage
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import Target, prod
from tinygrad.renderer import TinyELF
from tinygrad.renderer.xdna_delta import DELTA_SHAPES, delta_metadata, delta_step, validate_delta
from tinygrad.runtime.ops_xdna import XDNAPointer, XDNAProgram
from test.device.xdna.test_xdna_bf16 import renderer

def executable(meta):
  encoded = json.dumps(meta).encode()
  return b'XDNA\1'+struct.pack('<III',len(encoded),1,4)+encoded+b'p'+bytes(4)

def storage(device,size):
  backing = ctypes.create_string_buffer(size)
  addr = ctypes.addressof(backing)
  bo = SimpleNamespace(device=device,handle=1,address=addr,size=size,backing=backing)
  return BufferStorage(XDNAPointer(addr,bo,size),bo)

class TestXDNADelta(unittest.TestCase):
  @Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0)
  def test_chained_inplace_updates_bind_the_original_buffer_view(self):
    shape = DELTA_SHAPES[0]
    parent = Tensor(UOp.new_buffer('XDNA',prod(shape)+32,dtypes.float32))
    controls = Tensor.empty(*DELTA_SHAPES[2],device='XDNA')
    view = parent[16:-16].reshape(shape)
    state,_ = delta_step(controls,view,inplace=True)
    _,readout = delta_step(controls,state,inplace=True)
    linear,externs = readout.linear_with_externs()
    # The first write must survive even though only the second readout is requested.
    first,second = linear.src
    for call in (first,second):
      self.assertEqual((call.body.arg.ins,call.body.arg.outs),((0,2),(0,1)))
      buf,start = call.src[1].contiguous_view()
      self.assertIs(externs[buf.arg.slot],parent.uop)
      self.assertEqual((start,call.src[1].numel()),(16,prod(shape)))
    with self.assertRaisesRegex(ValueError,'state buffer'): delta_step(controls,view+1,inplace=True)

  @Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0)
  def test_program_outputs_and_direct_bindings(self):
    c,s = (Tensor.empty(*shape,device='XDNA') for shape in DELTA_SHAPES[2:])
    state,core = delta_step(c,s)
    self.assertEqual((state.shape,core.shape),DELTA_SHAPES[:2])
    call, = state.schedule_linear(core).src
    def compile_source(source):
      spec = json.loads(source)
      self.assertIn('delta_rows',spec.pop('source'))
      self.assertIn('aie.runtime_sequence',spec.pop('design'))
      return executable(spec)
    ren = renderer()
    with patch.object(ren.compiler,'compile_cached',side_effect=compile_source): prg = do_to_program(call.body,ren)
    self.assertEqual((prg.arg.outs,prg.arg.ins),((0,1),(2,3)))
    obj,dev = TinyELF.from_program(prg),MagicMock()
    run = XDNAProgram(dev,obj)
    sizes = [p['buffer_size'] for p in run.meta['params']]
    bos = [SimpleNamespace(device=dev.raw,address=(i+1)<<24,handle=i+1,size=size+256) for i,size in enumerate(sizes)]
    args = [XDNAPointer(bo.address+64,bo,size,64) for bo,size in zip(bos,sizes)]
    run(*args)
    order = (2,3,0,1)
    dev.raw.run.assert_called_once_with([bos[i] for i in order],timeout_ms=10000,views=[(64,sizes[i]) for i in order])
    dev.allocator.alloc.assert_not_called()
    for alias in ([args[3],*args[1:]], [args[0],XDNAPointer(1<<30,bos[0],sizes[1],128),*args[2:]]):
      with self.assertRaisesRegex(ValueError,'overlapping writable'): run(*alias)
    self.assertEqual(dev.raw.run.call_count,1)
    sig = ((None,AddrSpace.GLOBAL,dtypes.int32,(sizes[0]//4,)),*obj.signature[1:])
    with self.assertRaisesRegex(ValueError,'global FP32'): XDNAProgram(dev,TinyELF(obj.lib,obj.name,obj.target,sig))
    for bad in (Tensor.empty(16,387,device='XDNA',dtype=dtypes.int32),Tensor.empty(387,16,device='XDNA').T):
      with self.assertRaisesRegex(ValueError,'contiguous FP32'): delta_step(bad,s)
    with self.assertRaisesRegex(ValueError,'same XDNA'): delta_step(c,Tensor.empty(*s.shape,device='CPU'))

  def test_both_staged_outputs_publish_after_success(self):
    dev = MagicMock()
    meta = delta_metadata()
    sizes = [p['buffer_size'] for p in meta['params']]
    for key,bad in (('write',1),('scalar',0),('buffer_size',float(sizes[0]))):
      params = [{**meta['params'][0],key:bad},*meta['params'][1:]]
      with self.assertRaisesRegex(ValueError,'metadata'): validate_delta({**meta,'params':params})
    sig = tuple((None,AddrSpace.GLOBAL,dtypes.float32,shape) for shape in DELTA_SHAPES)
    run = XDNAProgram(dev,TinyELF(executable(meta),'delta',Target('XDNA'),sig))
    dev.allocator.alloc.side_effect = lambda size: storage(dev.raw,size)
    inputs = [storage(dev.raw,s).buf for s in sizes[2:]]
    outputs = [ctypes.create_string_buffer(s) for s in sizes[:2]]
    args = [*(ctypes.addressof(buf) for buf in outputs),*inputs]
    def write(bos,**kwargs):
      for i,bo in enumerate(bos[2:]): ctypes.memset(bo.address,i+37,bo.size)
    def fail(bos,**kwargs):
      write(bos,**kwargs)
      raise RuntimeError('failed submit')
    dev.raw.run.side_effect = fail
    with self.assertRaisesRegex(RuntimeError,'failed submit'): run(*args)
    self.assertEqual([out.raw for out in outputs],[bytes(s) for s in sizes[:2]])
    dev.raw.run.side_effect = write
    run(*args)
    self.assertEqual([out.raw for out in outputs],[bytes([37+i])*s for i,s in enumerate(sizes[:2])])
    self.assertEqual(dev.allocator.free.call_count,4)

  @Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0)
  def test_inplace_binds_same_state_view_and_keeps_other_roles_disjoint(self):
    controls,state = (Tensor.empty(*shape,device='XDNA') for shape in DELTA_SHAPES[2:])
    _,readout = delta_step(controls,state,inplace=True)
    call, = readout.schedule_linear().src
    self.assertEqual((call.body.arg.ins,call.body.arg.outs),((0,2),(0,1)))
    dev,spec = MagicMock(),json.loads(call.body.src[2].arg)
    meta = {k:v for k,v in spec.items() if k not in ('source','design')}
    self.assertEqual(meta,delta_metadata(inplace=True,cores=getenv("XDNA_DELTA_CORES",4)))
    for bad in (False,1,'yes'):
      with self.assertRaisesRegex(ValueError,'metadata'): validate_delta({**meta,'inplace':bad})
    sizes = [p['buffer_size'] for p in meta['params']]
    sig = tuple((None,AddrSpace.GLOBAL,dtypes.float32,shape) for shape in DELTA_SHAPES[:3])
    run = XDNAProgram(dev,TinyELF(executable(meta),'inplace',Target('XDNA'),sig))
    state,core,controls = [storage(dev.raw,s+128).buf for s in sizes]
    args = [XDNAPointer(ptr+64,ptr.bo,size,64) for ptr,size in zip((state,core,controls),sizes)]
    run(*args)
    dev.allocator.alloc.assert_not_called()
    dev.raw.run.assert_called_once_with([controls.bo,state.bo,state.bo,core.bo],timeout_ms=10000,views=[(64,sizes[i]) for i in (2,0,0,1)])
    for slot in (1,2):
      alias = args.copy()
      alias[slot] = XDNAPointer(state+128,state.bo,sizes[slot],128)
      with self.assertRaisesRegex(ValueError,'overlapping writable'): run(*alias)
    self.assertEqual(dev.raw.run.call_count,1)

  def test_inplace_staging_reads_and_publishes_one_allocation_per_role(self):
    dev,meta = MagicMock(),delta_metadata(inplace=True)
    sig = tuple((None,AddrSpace.GLOBAL,dtypes.float32,shape) for shape in DELTA_SHAPES[:3])
    run = XDNAProgram(dev,TinyELF(executable(meta),'inplace',Target('XDNA'),sig))
    state_size,core_size,controls_size = [p['buffer_size'] for p in meta['params']]
    dev.allocator.alloc.side_effect = lambda size: storage(dev.raw,size)
    state,core,controls = (storage(dev.raw,s).buf for s in (state_size+2,core_size+2,controls_size))
    for state_view in (int(state)+1,XDNAPointer(state+1,state.bo,state_size,1)):
      with self.subTest(host=type(state_view) is int):
        args = state_view,int(core)+1,controls
        for val,fail in ((13,False),(21,True),(37,False)):
          ctypes.memset(state+1,val,state_size)
          ctypes.memset(core+1,0,core_size)
          def execute(bos,timeout_ms,views):
            self.assertIs(bos[0],controls.bo)
            self.assertIs(bos[1],bos[2])
            self.assertEqual(views,[(0,s) for s in (controls_size,state_size,state_size,core_size)])
            self.assertEqual(bytes(bos[1].backing),bytes([val])*state_size)
            ctypes.memset(bos[2].address,val+1,state_size)
            ctypes.memset(bos[3].address,val,core_size)
            if fail: raise RuntimeError('failed submit')
          dev.raw.run.side_effect = execute
          dev.allocator.reset_mock()
          if fail:
            with self.assertRaisesRegex(RuntimeError,'failed submit'): run(*args)
          else: run(*args)
          self.assertEqual(dev.allocator.alloc.call_count,2)
          self.assertEqual(dev.allocator.free.call_count,2)
          self.assertEqual(bytes(state.bo.backing),b'\0'+bytes([val if fail else val+1])*state_size+b'\0')
          self.assertEqual(bytes(core.bo.backing),b'\0'+bytes([0 if fail else val])*core_size+b'\0')
