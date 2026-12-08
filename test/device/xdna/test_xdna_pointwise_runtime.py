import ctypes, unittest
from unittest.mock import MagicMock
from tinygrad import dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import Target
from tinygrad.renderer import TinyELF
from tinygrad.runtime.ops_xdna import XDNAPointer, XDNAProgram
from test.device.xdna.test_xdna_delta import executable, storage

class TestXDNAPointwiseRuntime(unittest.TestCase):
  def setUp(self):
    self.dev = MagicMock()
    self.size = 6144*4
    self.meta = {'pointwise':{'trips':6144,'chunk':3072,'compute_tiles':2,'roles':[1,0]},
                 'params':[{'buffer_size':self.size+offset+32,'itemsize':4,'offset':offset,'scalar':False,'write':i==0}
                           for i,offset in enumerate((64,128))]}
    self.sig = tuple((None,AddrSpace.GLOBAL,dtypes.float32,(p['buffer_size']//4,)) for p in self.meta['params'])
    self.run = XDNAProgram(self.dev,TinyELF(executable(self.meta),'pointwise',Target('XDNA'),self.sig))

  def test_composes_offsets_and_checks_actual_dma_overlap(self):
    # Place two logical arguments inside the same BO. Their allocations overlap,
    # but the actual output ends exactly where the input DMA begins.
    owner = storage(self.dev.raw,2*self.size+256).buf
    dst = XDNAPointer(owner+32,owner.bo,self.meta['params'][0]['buffer_size'],32)
    start = self.size-32
    src = XDNAPointer(owner+start,owner.bo,self.meta['params'][1]['buffer_size'],start)
    self.run(dst,src)
    self.dev.raw.run.assert_called_once_with([owner.bo,owner.bo],views=[(self.size+96,self.size),(96,self.size)],timeout_ms=10000)
    self.dev.allocator.alloc.assert_not_called()
    with self.assertRaisesRegex(ValueError,'overlapping writable'):
      self.run(dst,XDNAPointer(src-4,owner.bo,src.nbytes,start-4))
    with self.assertRaisesRegex(ValueError,'buffer view'):
      self.run(dst,XDNAPointer(src,owner.bo,src.nbytes-4,start))
    self.assertEqual(self.dev.raw.run.call_count,1)

  def test_stages_only_active_bytes_and_preserves_output_on_error(self):
    out,inp = [storage(self.dev.raw,p['buffer_size']+2).buf for p in self.meta['params']]
    # An unaligned NPU view and a host pointer exercise the same staging path.
    dst,src = XDNAPointer(out+1,out.bo,out.nbytes-2,1),int(inp)+1
    self.dev.allocator.alloc.side_effect = lambda size: storage(self.dev.raw,size)
    for value,fail in ((17,False),(29,True),(61,False)):
      ctypes.memset(src+128,value,self.size)
      ctypes.memset(out,73,out.nbytes)
      def submit(bos,*,views,timeout_ms):
        self.assertEqual(views,[(0,self.size)]*2)
        self.assertEqual(ctypes.string_at(bos[0].address,self.size),bytes([value])*self.size)
        ctypes.memset(bos[1].address,value+1,self.size)
        if fail: raise RuntimeError('failed submit')
      self.dev.raw.run.side_effect = submit
      if fail:
        with self.assertRaisesRegex(RuntimeError,'failed submit'): self.run(dst,src)
      else: self.run(dst,src)
      self.assertEqual(bytes(out.bo.backing),bytes([73])*65+bytes([73 if fail else value+1])*self.size+bytes([73])*33)
    self.assertEqual(self.dev.allocator.free.call_count,6)

  def test_rejects_incompatible_signature(self):
    for space,dtype in ((AddrSpace.REG,dtypes.float32),(AddrSpace.GLOBAL,dtypes.int16)):
      sig = (*self.sig[:1],(None,space,dtype,(self.meta['params'][1]['buffer_size']//dtype.itemsize,)))
      with self.assertRaisesRegex(ValueError,'pointwise operand'):
        XDNAProgram(self.dev,TinyELF(executable(self.meta),'pointwise',Target('XDNA'),sig))
