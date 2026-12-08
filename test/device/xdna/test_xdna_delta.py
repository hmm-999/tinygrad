import ctypes, json, struct, unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from tinygrad import Context, Tensor, dtypes
from tinygrad.codegen import do_to_program
from tinygrad.device import BufferStorage
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import Target
from tinygrad.renderer import TinyELF
from tinygrad.renderer.xdna_delta import DELTA_SHAPES, delta_metadata, delta_step, validate_delta
from tinygrad.runtime.ops_xdna import XDNAPointer, XDNAProgram
from test.device.xdna.test_xdna_bf16 import renderer

def executable(meta):
  encoded = json.dumps(meta).encode()
  return b'XDNA\1'+struct.pack('<III',len(encoded),1,4)+encoded+b'p'+bytes(4)

class TestXDNADelta(unittest.TestCase):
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
    with self.assertRaisesRegex(ValueError,'four global FP32'): XDNAProgram(dev,TinyELF(obj.lib,obj.name,obj.target,sig))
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
    def storage(size):
      backing = ctypes.create_string_buffer(size)
      addr = ctypes.addressof(backing)
      bo = SimpleNamespace(device=dev.raw,handle=1,address=addr,size=size,backing=backing)
      return BufferStorage(XDNAPointer(addr,bo,size),bo)
    dev.allocator.alloc.side_effect = storage
    inputs = [storage(s).buf for s in sizes[2:]]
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
