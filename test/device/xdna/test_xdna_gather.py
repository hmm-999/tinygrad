import copy, unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from tinygrad.dtype import dtypes
from tinygrad.renderer.xdna_gather import match_gather, validate_gather
from tinygrad.runtime.ops_xdna import XDNAProgram, unpack_kernel
from tinygrad.uop.ops import UOp, Ops
from test.device.xdna import test_xdna

def gather_uops(tokens=7,vocab=257,width=513):
  out,idx,table = (UOp.param(i,dtype,(size,)) for i,dtype,size in
                   ((0,dtypes.float32,tokens*width),(1,dtypes.int32,tokens),(2,dtypes.float32,vocab*width)))
  token = UOp.range(tokens,0,dtype=dtypes.int32) if tokens > 1 else UOp.const(0,dtypes.int32)
  col = UOp.range(width,1,dtype=dtypes.int32)
  ids = idx.index(token).load()
  value = table.index(ids*width+col).load(UOp.const(0.,dtypes.float32),(ids.const_like(-1)<ids)&(ids<ids.const_like(vocab)))
  store = out.index(token*width+col).store(value)
  return [out,idx,table,*([token] if tokens > 1 else []),ids,col,value,store,store.end(col),
          *([store.end(token)] if tokens > 1 else [])]

class TestXDNAGather(unittest.TestCase):
  def test_masked_gather_contract(self):
    for tokens in (1,7):
      meta = match_gather(gather_uops(tokens))
      self.assertEqual(meta['gather'],{'shape':[tokens,257,513],'roles':[0,1,2]})
      self.assertEqual(unpack_kernel(test_xdna.TestXDNACompilerContract.executable(meta))[0],meta)
      self.assertLessEqual(meta['size'],16384)

  def test_rejects_other_operations(self):
    uops = gather_uops()
    value = next(u for u in uops if u.op is Ops.LOAD and len(u.src) == 3)
    for replacement in (value.replace(src=value.src[:1]),value.replace(src=(value.src[0],UOp.const(1.,dtypes.float32),value.src[2])),
                        value.replace(src=(value.src[0],value.src[1],UOp.const(True)))):
      self.assertIsNone(match_gather([u.substitute({value:replacement}) for u in uops]))

  def test_metadata_bounds(self):
    meta = match_gather(gather_uops())
    for shape in ([True,257,513],[7,0,513],[7,2**30,513],[7,257,514]):
      bad = copy.deepcopy(meta)
      bad['gather']['shape'] = shape
      with self.assertRaises(ValueError): validate_gather(bad)
    bad = copy.deepcopy(meta)
    bad['gather']['roles'] = [0,0,2]
    with self.assertRaises(ValueError): validate_gather(bad)
    bad = copy.deepcopy(meta)
    bad['params'][2]['buffer_size'] -= 4
    with self.assertRaises(ValueError): validate_gather(bad)

  def test_bad_device_request_never_reads_table(self):
    program = XDNAProgram.__new__(XDNAProgram)
    program.meta = match_gather(gather_uops(1))
    # Poisoned or corrupt output cannot become a host pointer into arbitrary memory.
    for request in (-2,257,2**31-1):
      program.dev = SimpleNamespace(packet_in=Mock(),packet_out=Mock(read=Mock(return_value=request.to_bytes(4,'little',signed=True))),raw=Mock())
      with patch('tinygrad.runtime.ops_xdna.ctypes.string_at',return_value=bytes(4)) as read:
        with self.assertRaisesRegex(RuntimeError,'row request'): program._gather((100,200,300),False,None)
        read.assert_called_once_with(200,4)

if __name__ == '__main__': unittest.main()
