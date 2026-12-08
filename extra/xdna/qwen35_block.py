"""Run the first Qwen3.5-2B recurrent block with FLM's packed weights and FP32 activations/state."""
import numpy as np
from tinygrad import Context, Tensor, UOp, dtypes
from tinygrad.llm.model import GatedDeltaNetBlock, SSMConfig, TransformerConfig
from tinygrad.renderer.xdna_q4k import q4k_gemv
from extra.xdna.q4k_weights import decode_q4k

class PackedProjection:
  def __init__(self, packed:np.ndarray, device:str, implementation:str):
    self.weight = Tensor(packed.copy(),device=device).realize()
    self.implementation = implementation

  def __call__(self, x:Tensor) -> Tensor:
    if x.shape[:-1] != (1,1): raise ValueError('the packed projection currently supports one sequence and one decode token')
    return q4k_gemv(x.flatten(),self.weight,implementation=self.implementation).reshape(1,1,-1)

def build_qwen35_block(weights:dict[str,np.ndarray], device:str='XDNA', implementation:str='vector') -> GatedDeltaNetBlock:
  """Load block 0 in tinygrad. CPU verification expands the six Q4_K matrices once at load time."""
  if device.split(':')[0] not in ('XDNA','CPU'): raise ValueError('block comparison supports XDNA and CPU devices')
  if implementation not in ('vector','scalar'): raise ValueError('unknown XDNA Q4_K implementation')
  ssm = SSMConfig(conv_kernel=4,state_size=128,group_count=16,time_step_rank=16,inner_size=2048,silu_gate=True)
  config = TransformerConfig(num_blocks=1,dim=2048,hidden_dim=6144,n_heads=8,n_kv_heads=2,norm_eps=1e-6,vocab_size=248320,
                             head_dim=256,v_head_dim=256,rope_theta=10000000,rope_dim=64,max_context=262144,ssm=ssm)
  with Context(DEV=device):
    block = GatedDeltaNetBlock(config,ssm)
    def dense(name): return Tensor(np.ascontiguousarray(weights[name],dtype=np.float32).copy(),device=device).realize()
    for key,attr in [('qkv','attn_qkv'),('z','attn_gate'),('out','ssm_out'),('gate','ffn_gate'),('up','ffn_up'),('down','ffn_down')]:
      if device.split(':')[0] == 'XDNA': setattr(block,attr,PackedProjection(weights[key],device,implementation))
      else: getattr(block,attr).weight = Tensor(decode_q4k(weights[key]),device=device).realize()
    block.ssm_alpha.weight,block.ssm_beta.weight = dense('alpha'),dense('beta')
    block.ssm_conv1d['weight'] = dense('conv').T
    block.ssm_a,block.ssm_dt['bias'] = dense('a'),dense('dt')
    block.attn_norm.weight,block.ffn_norm.weight,block.ssm_norm.weight = dense('input_norm'),dense('post_norm'),dense('ssm_norm')
    block._init_state(Tensor.empty(1,1,2048,device=device))
    block.conv_state.realize(block.recurrent_state)
  return block

def block_step(block:GatedDeltaNetBlock, embedding:Tensor, position:int|UOp) -> Tensor:
  """Run a single token; position zero resets both the causal convolution and gated-delta history."""
  if embedding.shape != (2048,) or embedding.dtype != dtypes.float32 or embedding.device != block.conv_state.device:
    raise ValueError('expected a 2048-element FP32 token embedding on the block device')
  with Context(DEV=embedding.device): return block(embedding.reshape(1,1,2048),(position,))[0].flatten()
