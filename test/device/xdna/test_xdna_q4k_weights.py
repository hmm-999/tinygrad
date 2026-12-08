import hashlib, math, pathlib, struct, tempfile, unittest
import numpy as np
from extra.xdna.q4k_weights import _q8_input, _qwen35_tiles, decode_q4k, decode_q8_row, load_qwen35_qkv_input
from extra.xdna.qwen35_block_weights import load_qwen35_block
from tinygrad import Tensor

class TestXDNAQ4KWeights(unittest.TestCase):
  def test_decode_across_group_and_tile_boundaries(self):
    rng = np.random.default_rng(51)
    tiles = rng.integers(0,256,(2,2,4736),dtype=np.uint8)
    expected = np.empty((64,512),dtype=np.float32)
    for r in range(64):
      for block in range(2):
        tile = tiles[r//32,block]
        row = r%32
        # Exactly representable BF16s including nonzero low bytes, both signs, and distinct rows and blocks.
        s,m = 0x3a80 + r*2 + block, 0xbe80 + block*2 + r
        struct.pack_into('<H',tile,4608+2*row,s)
        struct.pack_into('<H',tile,4672+2*row,m)
        scale = struct.unpack('<f',struct.pack('<I',s << 16))[0]
        offset = struct.unpack('<f',struct.pack('<I',m << 16))[0]
        for c in range(256):
          group = c//32*32 + row
          code = int(tile[512+c*16+row//2]) >> (row%2*4) & 15
          expected[r,block*256+c] = scale*int(tile[group])*code + offset*int(tile[256+group])
    for data in (tiles,tiles.view(np.int8)):
      actual = decode_q4k(data)
      self.assertEqual(actual.dtype,np.float32)
      np.testing.assert_array_equal(actual,expected)

  def test_reject_incompatible_packing(self):
    for a in (np.empty((4736,),np.uint8),np.empty((1,1,5120),np.uint8),np.empty((1,1,4736),np.int32)):
      with self.assertRaises(ValueError): decode_q4k(a)

  def test_checkpoint_tiles_validate_grid_and_content(self):
    tile_bytes = np.random.default_rng(2).integers(-128,128,(1,3,4736),dtype=np.int8)
    weight = Tensor(tile_bytes,device='CPU')
    digest = hashlib.sha256(tile_bytes).hexdigest()
    checked = _qwen35_tiles(weight,digest,(1,3))
    np.testing.assert_array_equal(checked,tile_bytes.view(np.uint8))
    self.assertFalse(checked.flags.writeable)
    # Transposing the grid preserves the byte count, but would interchange input and output blocks.
    with self.assertRaisesRegex(ValueError,'layout'): _qwen35_tiles(weight,digest,(3,1))
    with self.assertRaisesRegex(ValueError,'digest'): _qwen35_tiles(weight,'0'*64,(1,3))

  def test_token_embedding_and_first_norm(self):
    # An independent scalar packing of two Q8 tiles with varying signed codes and gains.
    rng = np.random.default_rng(177)
    packed = rng.integers(0,256,(2,8704),dtype=np.uint8)
    gains = np.arange(512,dtype=np.uint16)%127 + 0x3f00
    row = 17
    def widen(word): return struct.unpack('<f',struct.pack('<I',int(word)<<16))[0]
    def rounded(x):
      hi,lo = divmod(struct.unpack('<I',struct.pack('<f',x))[0],1<<16)
      return widen(hi + int(lo>0x8000 or (lo==0x8000 and hi%2==1)))
    products = []
    for i in range(512):
      tile,col = divmod(i,256)
      scale = 0xbb81 + i//32 # negative BF16 values with a fractional mantissa
      code = i%255 - 127
      struct.pack_into('<H',packed[tile],2*(32*(col//32)+row),scale)
      struct.pack_into('b',packed[tile],512+col*32+row,code)
      products.append(widen(scale)*code)
    np.testing.assert_array_equal(decode_q8_row(packed,row),products)
    embedding = [rounded(x) for x in products]
    self.assertTrue(any(a!=b for a,b in zip(products,embedding)))
    inv_rms = np.float32(1/math.sqrt(math.fsum(v*v for v in embedding)/512+1e-6))
    expected = [rounded(np.float32(v*widen(g))*inv_rms) for v,g in zip(embedding,gains)]
    np.testing.assert_array_equal(_q8_input(packed,row,gains),expected)

  def test_model_input_rejects_bad_id_and_unpinned_weights(self):
    with tempfile.TemporaryDirectory() as directory:
      checkpoint = pathlib.Path(directory)/'model.q4nx'
      for token in (-1,248320,True,1.5):
        with self.assertRaisesRegex(ValueError,'token ID'): load_qwen35_qkv_input(checkpoint,token)
        with self.assertRaisesRegex(ValueError,'token ID'): load_qwen35_block(checkpoint,(248045,token))
      with self.assertRaisesRegex(ValueError,'token ID'): load_qwen35_block(checkpoint,())
      checkpoint.write_bytes(b'wrong checkpoint')
      with self.assertRaisesRegex(ValueError,'digest'): load_qwen35_qkv_input(checkpoint,248045)
      with self.assertRaisesRegex(ValueError,'digest'): load_qwen35_block(checkpoint,(248045,846))

if __name__ == '__main__': unittest.main()
