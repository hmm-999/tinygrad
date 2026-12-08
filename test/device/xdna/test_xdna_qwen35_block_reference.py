import unittest
import numpy as np
from extra.xdna.qwen35_block_reference import block_reference_step
from tinygrad import Context, Tensor
from tinygrad.llm.model import GatedDeltaNetBlock, SSMConfig, TransformerConfig
from tinygrad.nn.state import get_state_dict

class TestQwen35BlockReference(unittest.TestCase):
  @Context(DEV='CPU')
  def test_two_steps_and_reset_against_tinygrad_model(self):
    # Tiny shapes exercise the same time ordering, SiLU gate and [V,K] state layout as the real checkpoint.
    ssm = SSMConfig(4,3,2,2,6,silu_gate=True)
    config = TransformerConfig(1,6,7,2,2,1e-6,15,3,10_000.,2,3,max_context=8,ssm=ssm)
    block = GatedDeltaNetBlock(config,ssm)
    names = {'attn_norm.weight':'input_norm','ffn_norm.weight':'post_norm','attn_qkv.weight':'qkv','attn_gate.weight':'z','ssm_out.weight':'out',
             'ssm_alpha.weight':'alpha','ssm_beta.weight':'beta','ssm_dt.bias':'dt','ssm_a':'a','ssm_norm.weight':'ssm_norm',
             'ssm_conv1d.weight':'conv','ffn_gate.weight':'gate','ffn_up.weight':'up','ffn_down.weight':'down'}
    rng,weights = np.random.default_rng(801),{}
    for key,param in get_state_dict(block).items():
      value = rng.uniform(-1,1,param.shape).astype(np.float32)
      if key == 'ssm_a': value = -np.abs(value)
      param.replace(Tensor(value,device='CPU'))
      weights[names[key]] = (value.T if key=='ssm_conv1d.weight' else value).astype(np.float64)
    embeddings = rng.standard_normal((2,6),dtype=np.float32)
    outputs = []
    for token,pos in ((0,0),(1,1),(1,0)):
      if pos == 0: conv,state = np.zeros((3,18)),np.zeros((2,3,3))
      expected = block_reference_step(weights,embeddings[token],conv,state)
      actual = block(Tensor(embeddings[token],device='CPU').reshape(1,1,-1),(pos,))[0].numpy().reshape(-1)
      np.testing.assert_allclose(actual,expected['output'],rtol=2e-5,atol=2e-6)
      conv,state = expected['conv_state'],expected['recurrent_state']
      np.testing.assert_allclose(block.conv_state.numpy()[0],conv,rtol=2e-5,atol=2e-6)
      np.testing.assert_allclose(block.recurrent_state.numpy()[0],state,rtol=2e-5,atol=2e-6)
      outputs.append(actual)
    self.assertGreater(np.max(abs(outputs[1]-outputs[2])),1e-3)
