import pathlib, struct, unittest
import numpy as np
from extra.xdna.q4k_weights import _bf16_rne
from extra.xdna.qwen35_logits_reference import q8_group_logits, qwen35_logits_reference

class TestQwen35LogitsReference(unittest.TestCase):
  def test_tiled_group_scales_and_vocabulary_order(self):
    rng = np.random.default_rng(175)
    dense = np.empty((64,512),dtype=np.float64)
    packed = np.zeros((2,2,8704),dtype=np.uint8)
    for row in range(64):
      for start in range(0,512,32):
        tile = packed[row//32,start//256]
        bits = int(rng.integers(0x3980,0x4000)) | (0x8000 if (row+start//32)%2 else 0)
        struct.pack_into('<H',tile,(start%256+row%32)*2,bits)
        codes = rng.integers(-128,128,32,dtype=np.int8)
        tile[512+(start%256)*32+row%32:512+(start%256+32)*32:32] = codes.view(np.uint8)
        dense[row,start:start+32] = struct.unpack('<f',struct.pack('<I',bits<<16))[0]*codes.astype(np.float64)
    x = rng.normal(size=(3,512))
    expected = x @ dense.T
    self.assertGreater(abs(expected - x @ _bf16_rne(dense).T).max(),1e-4)
    np.testing.assert_allclose(q8_group_logits(packed,x),expected,atol=1e-11,rtol=1e-12)

  def test_invalid_hidden(self):
    for hidden in (np.zeros(1),np.zeros((0,2048)),np.zeros((1,1,2048)),np.full(2048,np.nan)):
      with self.assertRaisesRegex(ValueError,'decoder outputs'): qwen35_logits_reference(pathlib.Path('missing.q4nx'),hidden)

if __name__=='__main__': unittest.main()
