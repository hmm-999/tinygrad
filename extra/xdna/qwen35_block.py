"""Run Qwen3.5-2B recurrent and full-attention decode blocks with FLM's packed weights."""
import numpy as np
from tinygrad import Context, Tensor, UOp, dtypes
from tinygrad.llm.model import GatedDeltaNetBlock, SSMConfig, TransformerBlock, TransformerConfig
from tinygrad.renderer.xdna_q4k import q4k_gemv
from extra.xdna.q4k_weights import decode_q4k

class PackedProjection:
  def __init__(self, packed:np.ndarray, device:str, implementation:str):
    self.weight = Tensor(packed.copy(),device=device).realize()
    self.implementation = implementation

  def __call__(self, x:Tensor) -> Tensor:
    if x.shape[:-1] != (1,1): raise ValueError('the packed projection currently supports one sequence and one decode token')
    return q4k_gemv(x.flatten(),self.weight,implementation=self.implementation).reshape(1,1,-1)

def build_qwen35_block(weights:dict[str,np.ndarray], device:str='XDNA', implementation:str='vector',
                       max_context:int=262144) -> GatedDeltaNetBlock|TransformerBlock:
  """Build one decoder block. CPU verification expands Q4_K matrices once at load time."""
  if device.split(':')[0] not in ('XDNA','CPU'): raise ValueError('block comparison supports XDNA and CPU devices')
  if implementation not in ('vector','scalar'): raise ValueError('unknown XDNA Q4_K implementation')
  if type(max_context) is not int or not 1<=max_context<=262144: raise ValueError('expected a decode context of 1 to 262144 tokens')
  ssm = SSMConfig(conv_kernel=4,state_size=128,group_count=16,time_step_rank=16,inner_size=2048,silu_gate=True) if 'qkv' in weights else None
  config = TransformerConfig(num_blocks=1,dim=2048,hidden_dim=6144,n_heads=8,n_kv_heads=2,norm_eps=1e-6,vocab_size=248320,
                             head_dim=256,v_head_dim=256,rope_theta=10000000,rope_dim=64,max_context=max_context,ssm=ssm,
                             qk_norm=0 if ssm else 256,attn_output_gate=ssm is None)
  with Context(DEV=device):
    def dense(name): return Tensor(np.ascontiguousarray(weights[name],dtype=np.float32).copy(),device=device).realize()
    if ssm is not None:
      block = GatedDeltaNetBlock(config,ssm)
      projections = [('qkv','attn_qkv'),('z','attn_gate'),('out','ssm_out')]
      block.ssm_alpha.weight,block.ssm_beta.weight = dense('alpha'),dense('beta')
      block.ssm_conv1d['weight'] = dense('conv').T
      block.ssm_a,block.ssm_dt['bias'],block.ssm_norm.weight = dense('a'),dense('dt'),dense('ssm_norm')
    else:
      block = TransformerBlock(config)
      projections = [('q','attn_q'),('k','attn_k'),('v','attn_v'),('out','attn_output')]
      block.attn_q_norm.weight,block.attn_k_norm.weight = dense('q_norm'),dense('k_norm')
    for key,attr in projections + [('gate','ffn_gate'),('up','ffn_up'),('down','ffn_down')]:
      if device.split(':')[0] == 'XDNA': setattr(block,attr,PackedProjection(weights[key],device,implementation))
      else: getattr(block,attr).weight = Tensor(decode_q4k(weights[key]),device=device).realize()
    block.attn_norm.weight,block.ffn_norm.weight = dense('input_norm'),dense('post_norm')
    block._init_state(Tensor.empty(1,1,2048,device=device))
    if isinstance(block,GatedDeltaNetBlock): block.conv_state.realize(block.recurrent_state)
    else: block.cache_kv.realize(block.freqs_cis)
  return block

def block_step(block:GatedDeltaNetBlock|TransformerBlock, embedding:Tensor, position:int|UOp) -> Tensor:
  """Run one token at its cache position. Position zero starts a new sequence."""
  if embedding.shape != (2048,) or embedding.dtype != dtypes.float32 or embedding.device != block.attn_norm.weight.device:
    raise ValueError('expected a 2048-element FP32 activation on the block device')
  lo,hi = (position.vmin,position.vmax) if isinstance(position,UOp) else (position,position)
  if lo < 0 or hi >= block.config.max_context: raise ValueError('position exceeds the block context')
  with Context(DEV=embedding.device): return block(embedding.reshape(1,1,2048),(position,))[0].flatten()
