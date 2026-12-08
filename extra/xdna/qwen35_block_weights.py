"""Load linear-attention block 0 of the pinned Qwen3.5-2B FLM checkpoint and its tied Q8 token embeddings."""
import hashlib, pathlib
import numpy as np
from extra.xdna.q4k_weights import QWEN35_FILE_SHA256, _bf16_rne, decode_q8_row
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import safe_load

def load_qwen35_block(path:pathlib.Path, token_ids:tuple[int,...]) -> tuple[dict[str,np.ndarray],np.ndarray]:
  """Return block weights and raw [T,2048] BF16 embeddings widened to FP32.

  qkv, z, out, gate, up and down retain the checkpoint's packed Q4_K bytes.
  alpha and beta are the 16 unpadded rows of the NPU's Q8_0 matrices, decoded to FP32.
  Dense conv is [tap, Q|K|V channel], a is the signed decay multiplier, and the three
  norm vectors contain the gains applied directly. All dense arrays are FP32.
  """
  if not token_ids or any(type(i) is not int or not 0 <= i < 248320 for i in token_ids): raise ValueError('expected Qwen3.5-2B token IDs')
  with path.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest() != QWEN35_FILE_SHA256: raise ValueError('Qwen3.5-2B checkpoint digest mismatch')
  tensors = safe_load(path)
  def block(name:str, shape:tuple[int,...], dtype) -> Tensor:
    t = tensors['model.layers.0.'+name]
    if t.shape != shape or t.dtype != dtype: raise ValueError(f'unexpected Qwen3.5-2B layout for {name}')
    return t
  weights = {}
  for key,name,grid in (('qkv','linear_attn.qkv_proj',(192,8)),('z','self_attn.gate_proj',(64,8)),('out','linear_attn.ssm_out_proj',(64,8)),
                        ('gate','mlp.gate_proj',(192,8)),('up','mlp.up_proj',(192,8)),('down','mlp.down_proj',(64,24))):
    weights[key] = block(name+'.weight',(*grid,4736),dtypes.int8).to('CPU').numpy().view(np.uint8)
  # FLM duplicates the sixteen physical heads to fill a 32-row tile. Its NPU
  # kernel multiplies signed codes by BF16 scales without rounding each weight to BF16.
  for key in ('alpha','beta'):
    tiles = block(f'linear_attn.ssm_{key}_proj.weight',(1,8,8704),dtypes.int8).to('CPU').numpy()[0]
    weights[key] = np.stack([decode_q8_row(tiles,row) for row in range(16)])
  for key,name,shape in (('conv','linear_attn.ssm_conv1d.weight',(4,6144)),('ssm_norm','linear_attn.ssm_norm.weight',(128,)),
                         ('input_norm','input_layernorm.weight',(2048,)),('post_norm','post_attention_layernorm.weight',(2048,))):
    bits = block(name,shape,dtypes.bfloat16).bitcast(dtypes.uint16).to('CPU').numpy()
    weights[key] = (bits.astype(np.uint32)<<16).view(np.float32)
  for key,name in (('a','linear_attn.ssm_a'),('dt','linear_attn.ssm_dt.bias')):
    weights[key] = block(name,(16,),dtypes.float32).to('CPU').numpy()
  head = tensors['lm_head.weight']
  if head.shape != (7760,8,8704) or head.dtype != dtypes.int8: raise ValueError('unexpected Qwen3.5-2B embedding layout')
  embeddings = np.stack([_bf16_rne(decode_q8_row(head[i//32].to('CPU').numpy(),i%32)) for i in token_ids])
  return weights,embeddings
