"""Load a prefix of the pinned Qwen3.5-2B FLM checkpoint and its tied Q8 token embeddings."""
import hashlib, pathlib
import numpy as np
from extra.xdna.q4k_weights import QWEN35_FILE_SHA256, _bf16_rne, decode_q8_row
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import safe_load

def _interleave_q_gate(tiles:np.ndarray) -> np.ndarray:
  # FLM's qwen35.py converter stores all eight Q heads before all eight gates.
  # A 256-channel head contains eight complete 32-row tiles. Move these groups
  # intact to present tinygrad's [head, Q or gate, channel] projection order.
  return tiles.reshape(2,8,8,*tiles.shape[1:]).swapaxes(0,1).reshape(tiles.shape)

def _block_weights(tensors:dict[str,Tensor], index:int) -> dict[str,np.ndarray]:
  def block(name:str, shape:tuple[int,...], dtype) -> Tensor:
    key = f'model.layers.{index}.{name}'
    t = tensors[key]
    if t.shape != shape or t.dtype != dtype: raise ValueError(f'unexpected Qwen3.5-2B layout for {key}')
    return t
  def packed(name,grid):
    return block(name+'.weight',(*grid,4736),dtypes.int8).to('CPU').numpy().view(np.uint8)
  def gain(name,shape):
    bits = block(name+'.weight',shape,dtypes.bfloat16).bitcast(dtypes.uint16).to('CPU').numpy()
    return (bits.astype(np.uint32)<<16).view(np.float32)
  weights = {key:packed('mlp.'+key+'_proj',grid) for key,grid in (('gate',(192,8)),('up',(192,8)),('down',(64,24)))}
  weights.update(input_norm=gain('input_layernorm',(2048,)), post_norm=gain('post_attention_layernorm',(2048,)))
  if (index+1)%4 == 0:
    weights.update(q=_interleave_q_gate(packed('self_attn.q_proj',(128,8))), k=packed('self_attn.k_proj',(16,8)), v=packed('self_attn.v_proj',(16,8)),
                   out=packed('self_attn.o_proj',(64,8)), q_norm=gain('self_attn.q_norm',(256,)), k_norm=gain('self_attn.k_norm',(256,)))
    return weights
  weights.update(qkv=packed('linear_attn.qkv_proj',(192,8)), z=packed('self_attn.gate_proj',(64,8)), out=packed('linear_attn.ssm_out_proj',(64,8)),
                 conv=gain('linear_attn.ssm_conv1d',(4,6144)), ssm_norm=gain('linear_attn.ssm_norm',(128,)))
  # FLM duplicates the sixteen physical heads to fill a 32-row tile. Its NPU
  # kernel multiplies signed codes by BF16 scales without rounding each weight to BF16.
  for key in ('alpha','beta'):
    tiles = block(f'linear_attn.ssm_{key}_proj.weight',(1,8,8704),dtypes.int8).to('CPU').numpy()[0]
    weights[key] = np.stack([decode_q8_row(tiles,row) for row in range(16)])
  for key,name in (('a','linear_attn.ssm_a'),('dt','linear_attn.ssm_dt.bias')):
    weights[key] = block(name,(16,),dtypes.float32).to('CPU').numpy()
  return weights

def load_qwen35_prefix(path:pathlib.Path, token_ids:tuple[int,...], depth:int=4) -> tuple[list[dict[str,np.ndarray]],np.ndarray]:
  """Load layers 0 through depth-1 and BF16 token embeddings widened to FP32.

  Every fourth layer uses full attention. Its q tiles encode both query and gate
  in per-head order. All other large matrices retain FLM's on-disk Q4_K layout.
  Recurrent alpha/beta contain the 16 unpadded Q8 rows expanded to FP32, conv
  is [tap, Q|K|V channel], and a is the signed decay multiplier.
  """
  if type(depth) is not int or not 1 <= depth <= 24: raise ValueError('expected Qwen3.5-2B prefix depth 1..24')
  if not token_ids or any(type(i) is not int or not 0 <= i < 248320 for i in token_ids): raise ValueError('expected Qwen3.5-2B token IDs')
  with path.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest() != QWEN35_FILE_SHA256: raise ValueError('Qwen3.5-2B checkpoint digest mismatch')
  tensors = safe_load(path)
  head = tensors['lm_head.weight']
  if head.shape != (7760,8,8704) or head.dtype != dtypes.int8: raise ValueError('unexpected Qwen3.5-2B embedding layout')
  embeddings = np.stack([_bf16_rne(decode_q8_row(head[i//32].to('CPU').numpy(),i%32)) for i in token_ids])
  return [_block_weights(tensors,i) for i in range(depth)],embeddings

def load_qwen35_block(path:pathlib.Path, token_ids:tuple[int,...]) -> tuple[dict[str,np.ndarray],np.ndarray]:
  weights,embeddings = load_qwen35_prefix(path,token_ids,depth=1)
  return weights[0],embeddings
