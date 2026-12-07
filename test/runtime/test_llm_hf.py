import json, pathlib, tempfile, unittest
import numpy as np
from tinygrad import Tensor, Context
from tinygrad.nn.state import safe_save, get_state_dict
from tinygrad.llm.model import Transformer

def reference_logits(ids, cfg, weights):
  """Independent NumPy Llama equations, using HF tensor names and float16 KV storage."""
  heads,kv_heads = cfg['num_attention_heads'],cfg['num_key_value_heads']
  width = cfg['hidden_size']//heads
  x = weights['model.embed_tokens.weight'][ids]
  angles = np.arange(len(ids),dtype=np.float32)[:,None] / cfg['rope_theta']**(np.arange(0,width,2,dtype=np.float32)/width)
  cos,sin = np.cos(angles)[None],np.sin(angles)[None]
  def norm(x,name): return x / np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+cfg['rms_norm_eps']) * weights[name]
  def linear(x,name): return x @ weights[name+'.weight'].T + weights.get(name+'.bias',0)
  def rotate(x):
    a,b = np.split(x,2,axis=-1)
    return np.concatenate((a*cos-b*sin,a*sin+b*cos),axis=-1)
  for layer in range(cfg['num_hidden_layers']):
    prefix = f'model.layers.{layer}.'
    h = norm(x,prefix+'input_layernorm.weight')
    q,k,v = (linear(h,prefix+f'self_attn.{part}_proj').reshape(len(ids),n,width).transpose(1,0,2)
             for part,n in (('q',heads),('k',kv_heads),('v',kv_heads)))
    q,k = rotate(q),rotate(k)
    k,v = (np.repeat(a.astype(np.float16).astype(np.float32),heads//kv_heads,axis=0) for a in (k,v))
    scores = q @ k.transpose(0,2,1) / np.float32(width**0.5)
    scores = np.where(np.triu(np.ones((len(ids),len(ids)),dtype=bool),1),-np.inf,scores)
    probs = np.exp(scores-scores.max(axis=-1,keepdims=True))
    attention = (probs/probs.sum(axis=-1,keepdims=True) @ v).transpose(1,0,2).reshape(len(ids),-1)
    x = x + linear(attention,prefix+'self_attn.o_proj')
    h = norm(x,prefix+'post_attention_layernorm.weight')
    gate = linear(h,prefix+'mlp.gate_proj')
    x = x + linear(gate/(1+np.exp(-gate))*linear(h,prefix+'mlp.up_proj'),prefix+'mlp.down_proj')
  output = weights['model.embed_tokens.weight'] if cfg['tie_word_embeddings'] else weights['lm_head.weight']
  return norm(x[-1:], 'model.norm.weight') @ output.T

class TestHFLlama(unittest.TestCase):
  def setUp(self): self.enterContext(Context(DEV='CPU'))

  def checkpoint(self,tied=True,bias=False):
    root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    cfg = dict(architectures=['LlamaForCausalLM'],hidden_size=8,intermediate_size=12,num_hidden_layers=2,num_attention_heads=2,
               num_key_value_heads=1,rms_norm_eps=1e-5,vocab_size=17,max_position_embeddings=16,rope_theta=10000.,
               tie_word_embeddings=tied,attention_bias=bias,hidden_act='silu')
    names = {'token_embd.weight':('model.embed_tokens.weight',(17,8)), 'output_norm.weight':('model.norm.weight',(8,))}
    if not tied: names['output.weight'] = ('lm_head.weight',(17,8))
    for layer in range(2):
      mapping = {'attn_norm.weight':('input_layernorm.weight',(8,)),'ffn_norm.weight':('post_attention_layernorm.weight',(8,))}
      for dst,src,rows in (('q','q',8),('k','k',4),('v','v',4),('output','o',8)):
        mapping[f'attn_{dst}.weight'] = (f'self_attn.{src}_proj.weight',(rows,8))
        if bias: mapping[f'attn_{dst}.bias'] = (f'self_attn.{src}_proj.bias',(rows,))
      for part,shape in (('gate',(12,8)),('up',(12,8)),('down',(8,12))): mapping[f'ffn_{part}.weight'] = (f'mlp.{part}_proj.weight',shape)
      names.update({f'blk.{layer}.{n}':(f'model.layers.{layer}.{s}',shape) for n,(s,shape) in mapping.items()})
    rng = np.random.default_rng(31)
    weights = {key:rng.normal(0,0.1,shape).astype(np.float32) for key,shape in names.values()}
    safe_save({k:Tensor(v,device='CPU') for k,v in weights.items()},str(root/'model.safetensors'))
    (root/'config.json').write_text(json.dumps(cfg))
    return root,cfg,names,weights

  def test_weight_mapping_tying_and_logits(self):
    for tied,bias in ((True,False),(False,True)):
      with self.subTest(tied=tied,bias=bias):
        root,cfg,names,weights = self.checkpoint(tied,bias)
        model,_ = Transformer.from_hf(root,8,realize=True)
        self.assertEqual((model.config.max_context,model.config.n_kv_heads,model.config.num_blocks),(8,1,2))
        for name,(key,_) in names.items(): np.testing.assert_array_equal(get_state_dict(model)[name].numpy(),weights[key])
        self.assertEqual(model.token_embd.weight.uop is model.output.weight.uop,tied)
        ids = Tensor([[1,2,3]],device='CPU')
        logits = model.logits(ids,0).numpy()
        self.assertEqual(logits.shape,(1,17))
        self.assertTrue(np.isfinite(logits).all())
        np.testing.assert_allclose(logits,reference_logits([1,2,3],cfg,weights),rtol=3e-4,atol=1e-5)
        decoded = model.logits(Tensor([[4]],device='CPU'),3).numpy()
        np.testing.assert_allclose(decoded,reference_logits([1,2,3,4],cfg,weights),rtol=3e-4,atol=1e-5)
        # Sampling uses the same exposed logits; near-zero temperature is greedy.
        self.assertEqual(model.forward(ids,Tensor(0.,device='CPU'),0).item(),int(logits.argmax()))

  def test_rejects_unsupported_configs(self):
    root,cfg,_,_ = self.checkpoint()
    for update in ({'rope_scaling':{'factor':2}},{'hidden_act':'gelu'},{'mlp_bias':True},{'quantization_config':{'quant_method':'gptq'}},
                   {'rope_parameters':{'rope_type':'yarn'}},{'sliding_window':8}):
      (root/'config.json').write_text(json.dumps(cfg|update))
      with self.assertRaises(NotImplementedError): Transformer.from_hf(root)
    (root/'config.json').write_text(json.dumps(cfg))
    with self.assertRaises(NotImplementedError): Transformer.from_hf(root,shard=2)
    with self.assertRaises(ValueError): Transformer.from_hf(root,max_context=0)
    for update in ({'num_attention_heads':0},{'num_key_value_heads':0},{'head_dim':3}):
      (root/'config.json').write_text(json.dumps(cfg|update))
      with self.assertRaises(ValueError): Transformer.from_hf(root)

if __name__ == '__main__': unittest.main()
