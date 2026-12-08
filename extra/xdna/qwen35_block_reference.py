"""Single-token Qwen3.5 decoder block references, evaluated in FP64 on CPU.

The FLM checkpoint stores the signed decay coefficient and effective RMSNorm gains.
The reference keeps these stored values and the decoded FP32 Q4_K weights, and
does not round intermediate activations to BF16. Recurrent state layout is
[head, value, key]. Full attention rounds K/V at the cache write, before use.
"""
import numpy as np
from extra.xdna.q4k_weights import decode_q4k

def dense_block_weights(weights:dict[str,np.ndarray]) -> dict[str,np.ndarray]:
  return {name:(decode_q4k(w) if name in ('qkv','z','q','k','v','out','gate','up','down') else w).astype(np.float64) for name,w in weights.items()}

def _silu(x): return x*np.exp(-np.logaddexp(0,-x))
def _rms(x, gain): return x*gain/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)

def _residual_ffn(weights, residual):
  post_norm = _rms(residual,weights['post_norm'])
  gate,up = weights['gate'] @ post_norm, weights['up'] @ post_norm
  down = weights['down'] @ (_silu(gate)*up)
  return {'residual':residual,'post_norm':post_norm,'gate':gate,'up':up,'down':down,'output':residual+down}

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
  return {'input_norm':x,'qkv':qkv,'z':z,'alpha':alpha,'beta':beta,'decay':decay,'conv':activated,
          'conv_state':window[1:],'core':core,'recurrent_state':state,'attn_out':attn_out,**_residual_ffn(weights,h+attn_out)}

def full_attention_reference_step(weights:dict[str,np.ndarray], embedding:np.ndarray, kv_cache:np.ndarray, *,
                                  rope_dim:int=64, rope_theta:float=10_000_000., cache_dtype=np.float16) -> dict[str,np.ndarray]:
  """Append one text token to the valid [K/V, head, time, channel] prefix and return its block output."""
  h = embedding.astype(np.float64,copy=False)
  x = _rms(h,weights['input_norm'])
  head_dim = len(weights['k_norm'])
  qg = (weights['q'] @ x).reshape(-1,2,head_dim)
  k,v = ((weights[name] @ x).reshape(-1,head_dim) for name in ('k','v'))
  if kv_cache.ndim != 4 or kv_cache.shape[:2] != (2,len(k)) or kv_cache.shape[-1] != head_dim:
    raise ValueError('expected a valid [2, kv heads, past tokens, head dimension] cache prefix')
  if len(qg)%len(k) or not 0 < rope_dim <= head_dim or rope_dim%2: raise ValueError('invalid grouped heads or rotary dimension')
  # Text tokens use the same position on each multimodal RoPE axis. Pair the two halves of the rotary prefix.
  angle = kv_cache.shape[2] * rope_theta**(-np.arange(0,rope_dim,2,dtype=np.float64)/rope_dim)
  def rotate(a):
    z = (a[:,:rope_dim//2]+1j*a[:,rope_dim//2:rope_dim])*np.exp(1j*angle)
    return np.concatenate((z.real,z.imag,a[:,rope_dim:]),axis=-1)
  q = rotate(_rms(qg[:,0],weights['q_norm']))
  k = rotate(_rms(k,weights['k_norm']))
  # Round both K and V once when adding the new entry. Attention also reads this token back through the cache.
  new_kv = np.stack((k,v),axis=0)[:,:,None,:].astype(cache_dtype)
  kv = np.concatenate((kv_cache,new_kv),axis=2)
  keys,values = np.repeat(kv.astype(np.float64),len(q)//len(k),axis=1)
  scores = np.einsum('hd,htd->ht',q,keys)/np.sqrt(head_dim)
  exps = np.exp(scores-scores.max(axis=-1,keepdims=True))
  probs = exps/exps.sum(axis=-1,keepdims=True)
  core = np.einsum('ht,htd->hd',probs,values)
  gated = core*np.exp(-np.logaddexp(0,-qg[:,1]))
  attn_out = weights['out'] @ gated.ravel()
  return {'q':q,'k':k,'v':v,'kv_cache':kv,'probs':probs,'core':core,'attn_out':attn_out,**_residual_ffn(weights,h+attn_out)}
