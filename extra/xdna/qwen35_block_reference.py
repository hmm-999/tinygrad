"""Single-token Qwen3.5 linear-attention block reference, evaluated in FP64 on CPU.

The FLM checkpoint stores the signed decay coefficient and effective RMSNorm gains.
The reference keeps these stored values and the decoded FP32 Q4_K weights, and
does not round intermediate activations to BF16. State layout is [head, value, key].
"""
import numpy as np
from extra.xdna.q4k_weights import decode_q4k

def dense_block_weights(weights:dict[str,np.ndarray]) -> dict[str,np.ndarray]:
  return {name:(decode_q4k(w) if name in ('qkv','z','out','gate','up','down') else w).astype(np.float64) for name,w in weights.items()}

def _silu(x): return x*np.exp(-np.logaddexp(0,-x))
def _rms(x, gain): return x*gain/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)

def delta_step(q:np.ndarray, k:np.ndarray, value:np.ndarray, decay:np.ndarray, beta:np.ndarray, state:np.ndarray) -> tuple[np.ndarray,np.ndarray]:
  """Apply one delta update to each head, then query the updated state. q and k arrive unnormalized."""
  q = q / np.sqrt(np.sum(q*q,axis=-1,keepdims=True)+1e-6) / np.sqrt(q.shape[-1])
  k = k / np.sqrt(np.sum(k*k,axis=-1,keepdims=True)+1e-6)
  decayed = state*decay[:,None,None]
  delta = (value-np.einsum('hvk,hk->hv',decayed,k))*beta[:,None]
  updated = decayed + np.einsum('hv,hk->hvk',delta,k)
  return np.einsum('hvk,hk->hv',updated,q),updated

def block_reference_step(weights:dict[str,np.ndarray], embedding:np.ndarray, conv_state:np.ndarray,
                         recurrent_state:np.ndarray) -> dict[str,np.ndarray]:
  """Return the block output, all new states, and intermediates for one decode step. Inputs remain unmodified."""
  h = embedding.astype(np.float64,copy=False)
  x = _rms(h,weights['input_norm'])
  qkv,z = weights['qkv'] @ x, weights['z'] @ x
  alpha = weights['alpha'] @ x
  beta = np.exp(-np.logaddexp(0,-(weights['beta'] @ x)))
  decay = np.exp(weights['a']*np.logaddexp(0,alpha+weights['dt']))
  window = np.concatenate((conv_state,qkv[None]),axis=0)
  activated = _silu(np.sum(window*weights['conv'],axis=0))
  q,k,v = activated.reshape(3,len(beta),-1)
  core,state = delta_step(q,k,v,decay,beta,recurrent_state)
  gated = _rms(core,weights['ssm_norm'])*_silu(z.reshape(core.shape))
  attn_out = weights['out'] @ gated.ravel()
  residual = h+attn_out
  post_norm = _rms(residual,weights['post_norm'])
  gate,up = weights['gate'] @ post_norm, weights['up'] @ post_norm
  down = weights['down'] @ (_silu(gate)*up)
  return {'input_norm':x,'qkv':qkv,'z':z,'alpha':alpha,'beta':beta,'decay':decay,'conv':activated,
          'conv_state':window[1:],'core':core,'recurrent_state':state,'attn_out':attn_out,'residual':residual,
          'post_norm':post_norm,'gate':gate,'up':up,'down':down,'output':residual+down}
