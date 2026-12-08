import unittest
import numpy as np
from extra.xdna.qwen35_block_reference import full_attention_reference_step
from tinygrad import Context, Tensor
from tinygrad.llm.model import TransformerBlock, TransformerConfig
from tinygrad.nn.state import get_state_dict

class TestQwen35FullAttentionReference(unittest.TestCase):
  @Context(DEV='CPU')
  def test_partial_rope_gqa_gate_and_fp16_cache(self):
    # Four query heads share two KV heads. Only four of the eight channels in each head rotate.
    cfg = TransformerConfig(num_blocks=1,dim=7,hidden_dim=10,n_heads=4,n_kv_heads=2,norm_eps=1e-6,vocab_size=16,
                            head_dim=8,v_head_dim=8,rope_dim=4,rope_theta=10_000_000.,max_context=4,qk_norm=8,attn_output_gate=True)
    block = TransformerBlock(cfg)
    rng,weights = np.random.default_rng(35),{}
    names = {'attn_norm':'input_norm','ffn_norm':'post_norm','attn_q':'q','attn_k':'k','attn_v':'v','attn_output':'out',
             'attn_q_norm':'q_norm','attn_k_norm':'k_norm','ffn_gate':'gate','ffn_up':'up','ffn_down':'down'}
    for key,param in get_state_dict(block).items():
      w = rng.uniform(-0.6,0.6,param.shape).astype(np.float32)
      param.replace(Tensor(w,device='CPU'))
      weights[names[key.removesuffix('.weight')]] = w.astype(np.float64)
    embeddings = rng.normal(size=(2,7)).astype(np.float32)
    outputs = []
    for token,pos in ((0,0),(1,1),(1,0)):
      if pos == 0: cache = np.empty((2,2,0,8),np.float16)
      old = cache.copy()
      ref = full_attention_reference_step(weights,embeddings[token],cache,rope_dim=4)
      actual = block(Tensor(embeddings[token],device='CPU').reshape(1,1,-1),(pos,))[0].numpy().reshape(-1)
      np.testing.assert_allclose(actual,ref['output'],rtol=2e-5,atol=2e-6)
      np.testing.assert_array_equal(cache,old)
      cache = ref['kv_cache']
      np.testing.assert_array_equal(block.cache_kv.numpy()[:,0,:,:pos+1],cache)
      np.testing.assert_array_equal(cache[:,:,:pos],old)
      outputs.append(actual)
    self.assertGreater(np.max(abs(outputs[1]-outputs[2])),1e-3)
