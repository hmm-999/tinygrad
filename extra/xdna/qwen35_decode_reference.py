"""Teacher-forced FP64 logits for the complete pinned Qwen3.5-2B text decoder."""
import pathlib
from collections.abc import Sequence
import numpy as np
from extra.xdna.qwen35_block_reference import block_reference_step, dense_block_weights, full_attention_reference_step
from extra.xdna.qwen35_block_weights import load_qwen35_prefix
from extra.xdna.qwen35_logits_reference import qwen35_logits_reference

def _advance_layer(hidden:np.ndarray, packed:dict[str,np.ndarray]):
  weights = dense_block_weights(packed)
  if 'qkv' in weights:
    conv,state = np.zeros((3,6144)),np.zeros((16,128,128))
    for i,x in enumerate(hidden):
      step = block_reference_step(weights,x,conv,state)
      hidden[i],conv,state = step['output'],step['conv_state'],step['recurrent_state']
  else:
    kv = np.empty((2,2,0,256),dtype=np.float16)
    for i,x in enumerate(hidden):
      step = full_attention_reference_step(weights,x,kv)
      hidden[i],kv = step['output'],step['kv_cache']

def qwen35_decode_reference(path:pathlib.Path, token_ids:Sequence[int], positions:Sequence[int]) -> np.ndarray:
  """Return [len(positions),248320] next-token logits after consuming each requested zero-based position.

  Preserve position order and duplicates. Evaluate one dense layer across the entire causal prefix before releasing it.
  """
  tokens,wanted = tuple(token_ids),tuple(positions)
  if not tokens or any(type(t) is not int or not 0 <= t < 248320 for t in tokens): raise ValueError('expected Qwen3.5-2B token IDs')
  if any(type(p) is not int or not 0 <= p < len(tokens) for p in wanted): raise ValueError('logit position outside input sequence')
  if not wanted: return np.empty((0,248320),dtype=np.float64)
  layers,embeddings = load_qwen35_prefix(path,tokens[:max(wanted)+1],depth=24)
  hidden = embeddings.astype(np.float64)
  layers.reverse()
  while layers: _advance_layer(hidden,layers.pop())
  unique,inverse = np.unique(wanted,return_inverse=True)
  return qwen35_logits_reference(path,hidden[unique])[inverse]
