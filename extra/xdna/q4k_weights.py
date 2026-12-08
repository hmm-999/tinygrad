"""Decode FLM's on-disk 32 x 256 Q4_K tiles for host-side projection verification.

The byte order is specified by `_pack_q4k` in ROCm/FastFlowLM's
`flm-dev-kit/FLM_Q4NX_Converter/q4nx/model_converter.py` at revision
`7ad6ebdabff0464e4bb6ff3b6c5bf964bf0f65a4`. The reference retains FP32 weights
before the vendor dequantizer's optional BF16 output rounding.
"""
import hashlib, pathlib
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import safe_load

QWEN35_UP_NAME = 'model.layers.0.mlp.up_proj.weight'
QWEN35_UP_SHA256 = 'fc27c61a9c5494b171f0924d1fd79cda62d6f6dd77140049dc2dc09ae8d4fcb3'
QWEN35_GATE_NAME = 'model.layers.0.mlp.gate_proj.weight'
QWEN35_GATE_SHA256 = '1a0cdd5ffaf2721474366c888b49b86580566af5cbd0f82be444ee72a365e3f3'
QWEN35_DOWN_NAME = 'model.layers.0.mlp.down_proj.weight'
QWEN35_DOWN_SHA256 = '574b0da236207dc694ce1fe8f888d0fe1ae3c6f872968899303046b6cfb2f3a0'
QWEN35_QKV_NAME = 'model.layers.0.linear_attn.qkv_proj.weight'
QWEN35_QKV_SHA256 = '7d5d752373767e6aed5f176aec922ef86781d89ca35226e227fa1cdabd6eab6f'
QWEN35_FILE_SHA256 = 'cb07e36b8997f1ee680317b46fb6b3ded1544ddbc54d44404d4d3a4a84ca1ee2'

def _qwen35_tiles(weight:Tensor, digest:str, tile_grid:tuple[int,int]) -> np.ndarray:
  if weight.shape != (*tile_grid,4736) or weight.dtype != dtypes.int8: raise ValueError('unexpected Qwen3.5-2B projection layout')
  tiles = weight.to('CPU').numpy().view(np.uint8)
  if hashlib.sha256(tiles).hexdigest() != digest: raise ValueError('Qwen3.5-2B projection digest mismatch')
  tiles.setflags(write=False)
  return tiles

def load_qwen35_up(path:pathlib.Path) -> np.ndarray:
  """Read the exact Qwen3.5-2B projection used in the FLM benchmark."""
  return _qwen35_tiles(safe_load(path)[QWEN35_UP_NAME],QWEN35_UP_SHA256,(192,8))

def load_qwen35_gate(path:pathlib.Path) -> np.ndarray:
  return _qwen35_tiles(safe_load(path)[QWEN35_GATE_NAME],QWEN35_GATE_SHA256,(192,8))

def load_qwen35_down(path:pathlib.Path) -> np.ndarray:
  return _qwen35_tiles(safe_load(path)[QWEN35_DOWN_NAME],QWEN35_DOWN_SHA256,(64,24))

def _bf16_rne(values:np.ndarray) -> np.ndarray:
  bits = values.astype(np.float32,copy=False).view(np.uint32)
  return ((bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)

def decode_q8_row(row_tiles:np.ndarray, row:int) -> np.ndarray:
  """Decode one row of FLM Q8_0 tiles, retaining the full FP32 scale × signed-code product."""
  if (row_tiles.ndim != 2 or row_tiles.shape[1] != 8704 or row_tiles.dtype not in (np.uint8,np.int8) or
      type(row) is not int or not 0 <= row < 32): raise ValueError('expected FLM Q8_0 tiles and row 0..31')
  # embedding_q8_0.hpp stores eight BF16 group scales per row before the signed 8-bit codes.
  raw = row_tiles.view(np.uint8)
  scale_bits = np.ascontiguousarray(raw[:,:512]).view('<u2').reshape(-1,8,32)[:,:,row]
  scales = (scale_bits.astype(np.uint32) << 16).view(np.float32)
  codes = raw[:,512:].view(np.int8).reshape(-1,8,32,32)[:,:,:,row]
  return (scales[:,:,None]*codes).reshape(-1)

def _q8_input(row_tiles:np.ndarray, row:int, norm_bits:np.ndarray) -> np.ndarray:
  embedding = _bf16_rne(decode_q8_row(row_tiles,row))
  # rms_residual.cc uses the checkpoint gain directly. This CPU reference evaluates
  # the mean in FP64, then rounds the reciprocal RMS to FP32 and the output to BF16.
  # FLM uses a tile reduction and its own invsqrt instruction.
  gain = (norm_bits.astype(np.uint32) << 16).view(np.float32)
  inv_rms = np.float32(1.0 / np.sqrt(np.mean(embedding.astype(np.float64)**2) + 1e-6))
  return _bf16_rne((embedding*gain)*inv_rms)

def load_qwen35_qkv_input(path:pathlib.Path, token_id:int) -> tuple[np.ndarray,np.ndarray]:
  """Load the first linear-attention projection and CPU-reconstruct one normalized token input."""
  if type(token_id) is not int or not 0 <= token_id < 248320: raise ValueError('Qwen3.5-2B token ID outside vocabulary')
  # This reference depends on the tied LM head and norm as well as the packed projection.
  with path.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest() != QWEN35_FILE_SHA256: raise ValueError('Qwen3.5-2B checkpoint digest mismatch')
  weights = safe_load(path)
  tiles = _qwen35_tiles(weights[QWEN35_QKV_NAME],QWEN35_QKV_SHA256,(192,8))
  head, norm = weights['lm_head.weight'], weights['model.layers.0.input_layernorm.weight']
  if head.shape != (7760,8,8704) or head.dtype != dtypes.int8 or norm.shape != (2048,) or norm.dtype != dtypes.bfloat16:
    raise ValueError('unexpected Qwen3.5-2B embedding or first norm layout')
  row_tiles = head[token_id//32].to('CPU').numpy()
  norm_bits = norm.bitcast(dtypes.uint16).to('CPU').numpy()
  return tiles, _q8_input(row_tiles,token_id%32,norm_bits)

def decode_q4k(tiles:np.ndarray) -> np.ndarray:
  """Return row-major FP32 weights [out, in] from byte tiles [out // 32, in // 256, 4736]."""
  if tiles.ndim != 3 or tiles.shape[-1] != 4736 or min(tiles.shape[:2]) < 1 or tiles.dtype not in (np.uint8,np.int8):
    raise ValueError('expected 32 x 256 Q4_K tiles with 4736 bytes each')
  tiles = tiles.view(np.uint8)
  rows,cols,_ = tiles.shape
  def factors(group_offset:int, super_offset:int) -> np.ndarray:
    groups = tiles[...,group_offset:group_offset+256].reshape(rows,cols,8,32).swapaxes(2,3)
    bits = np.ascontiguousarray(tiles[...,super_offset:super_offset+64]).view('<u2').astype(np.uint32)
    return (bits << 16).view(np.float32)[...,None] * groups
  # Each column has 16 bytes, pairing consecutive output rows in low/high nibble order.
  pairs = tiles[...,512:4608].reshape(rows,cols,256,16)
  codes = np.stack((pairs & 15,pairs >> 4),axis=-1).reshape(rows,cols,8,32,32).transpose(0,1,4,2,3)
  # The converter already stores the negative sign in the BF16 minimum plane.
  weights = factors(0,4608)[...,None] * codes + factors(256,4672)[...,None]
  return weights.transpose(0,2,1,3,4).reshape(rows*32,cols*256)
