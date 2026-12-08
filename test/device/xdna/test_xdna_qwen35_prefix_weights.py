import pathlib, tempfile, unittest
import numpy as np
from extra.xdna.qwen35_block_weights import _interleave_q_gate, load_qwen35_prefix

class TestQwen35PrefixWeights(unittest.TestCase):
  def test_query_and_gate_share_one_packed_projection(self):
    rng = np.random.default_rng(72)
    stored = rng.integers(0,256,(128,8,4736),dtype=np.uint8)
    packed = _interleave_q_gate(stored)
    self.assertTrue(packed.flags.c_contiguous)
    self.assertEqual(packed.shape,stored.shape)
    for head in range(8):
      for half in range(2):
        src,dst = 64*half+8*head,16*head+8*half
        np.testing.assert_array_equal(packed[dst:dst+8],stored[src:src+8])

  def test_invalid_prefix_depth_is_rejected_before_open(self):
    with tempfile.TemporaryDirectory() as directory:
      for depth in (0,25,True,1.5):
        with self.subTest(depth=depth),self.assertRaisesRegex(ValueError,'depth'):
          load_qwen35_prefix(pathlib.Path(directory)/'missing.q4nx',(846,),depth)

if __name__=='__main__': unittest.main()
