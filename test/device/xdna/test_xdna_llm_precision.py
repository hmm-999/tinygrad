import pathlib, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Tensor, TinyJit, dtypes
from tinygrad.llm.model import Linear, Transformer, TransformerBlock, TransformerConfig
from tinygrad.nn.state import get_state_dict, load_state_dict
from tinygrad.uop.ops import Ops
from examples.xdna_llm import BF16Linear, configure_bf16_linears, load_models

LINEARS = ('attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down')

def config():
  return TransformerConfig(num_blocks=1,dim=8,hidden_dim=16,n_heads=2,n_kv_heads=1,norm_eps=1e-5,vocab_size=16,
                           head_dim=4,rope_theta=10000.0,rope_dim=4,v_head_dim=4,max_context=8,qkv_bias=True,attn_output_bias=True)

def layers(model): return [(block,name) for block in model.blk for name in LINEARS]+[(model,'output')]

def rounded_bf16(values):
  # Independent RNE reference for the finite FP32 values used in these tests.
  bits = np.asarray(values,dtype=np.float32).view(np.uint32)
  return ((bits+np.uint32(0x7fff)+((bits>>16)&1))&np.uint32(0xffff0000)).view(np.float32)

class ReferenceLinear:
  def __init__(self,layer):
    self.weight = Tensor(rounded_bf16(layer.weight.numpy()),device='CPU')
    self.bias = None if layer.bias is None else Tensor(layer.bias.numpy().copy(),device='CPU')

  def __call__(self,x):
    # Integer rounding keeps this reference independent of both BF16 casts and
    # the production wrapper. It also works inside Transformer @function graphs.
    bits = x.float().bitcast(dtypes.uint32)
    rounded = ((bits+0x7fff+((bits>>16)&1))&0xffff0000).bitcast(dtypes.float32)
    result = rounded.matmul(self.weight.T,dtype=dtypes.float32)
    return result if self.bias is None else result+self.bias

class TestXDNALLMPrecision(unittest.TestCase):
  def setUp(self):
    self.enterContext(Context(DEV='CPU',CACHELEVEL=0))
    Tensor.manual_seed(719)

  def test_linear_rounds_inputs_weights_and_keeps_float32_bias_and_output(self):
    inputs = np.array([[0x3f808000,0x3f818000,0xbf808001]],dtype=np.uint32).view(np.float32)
    weights = np.array([[0x3f818000,0xbf820001,0x3e008000],
                        [0x3f80ffff,0x3e81ffff,0xbf7f8000]],dtype=np.uint32).view(np.float32)
    bias_values = np.array([0x3e000001,0xbe800001],dtype=np.uint32).view(np.float32)
    for shape in ((1,3),(1,1,3)):
      for use_bias in (False,True):
        with self.subTest(shape=shape,bias=use_bias):
          weight = Tensor(weights,device='CPU').cast(dtypes.bfloat16).contiguous().realize()
          bias = Tensor(bias_values,device='CPU') if use_bias else None
          layer = BF16Linear(weight,bias)
          x = Tensor(inputs.reshape(shape),device='CPU')
          output = layer(x)
          self.assertEqual(output.dtype,dtypes.float32)
          self.assertTrue(any(u.op is Ops.CAST and u.dtype==dtypes.bfloat16 and u.src[0].dtype==dtypes.float32
                              for u in output.uop.toposort()))
          expected = rounded_bf16(inputs.reshape(shape))@rounded_bf16(weights).T
          if use_bias:
            self.assertEqual(layer.bias.dtype,dtypes.float32)
            np.testing.assert_array_equal(layer.bias.numpy().view(np.uint32),bias_values.view(np.uint32))
            expected += bias_values
          np.testing.assert_array_equal(output.numpy(),expected)
          unrounded = inputs.reshape(shape)@weights.T+(bias_values if use_bias else 0)
          self.assertGreater(float(np.max(np.abs(expected-unrounded))),1e-3)

  def test_conversion_preserves_tied_embeddings_and_shares_only_narrowed_linear_weights(self):
    model = Transformer(config())
    model.output.weight = model.token_embd.weight
    model.blk[0].ffn_gate.weight = model.blk[0].ffn_up.weight
    original = get_state_dict(model)
    original_values = {name:value.numpy().copy() for name,value in original.items()}
    embedding = model.token_embd.weight
    self.assertEqual(configure_bf16_linears(model),8)
    self.assertIs(model.token_embd.weight,embedding)
    self.assertEqual(model.token_embd.weight.dtype,dtypes.float32)
    self.assertIs(model.blk[0].ffn_gate.weight.uop,model.blk[0].ffn_up.weight.uop)
    self.assertIsNot(model.output.weight.uop,embedding.uop)
    narrowed = {f'blk.0.{name}.weight' for name in LINEARS}|{'output.weight'}
    state = get_state_dict(model)
    self.assertEqual(state.keys(),original.keys())
    for name,value in state.items():
      if name in narrowed:
        self.assertEqual(value.dtype,dtypes.bfloat16)
        np.testing.assert_array_equal(value.float().numpy(),rounded_bf16(original_values[name]))
      else:
        self.assertEqual(value.dtype,dtypes.float32)
        # Realization may replace an initial constant/random graph, so compare
        # values as well as the embedding identity that must remain untouched.
        np.testing.assert_array_equal(value.numpy(),original_values[name])
    self.assertTrue(all(type(getattr(parent,name)) is BF16Linear for parent,name in layers(model)))

  def test_changed_input_jit_replay_matches_independent_rounding(self):
    rng = np.random.default_rng(73)
    weights = rng.normal(size=(17,135)).astype(np.float32)
    layer = BF16Linear(Tensor(weights,device='CPU').cast(dtypes.bfloat16).contiguous().realize())
    @TinyJit
    def run(x): return layer(x).realize()
    for _ in range(4):
      inputs = rng.normal(size=(1,5,135)).astype(np.float32)
      actual = run(Tensor(inputs,device='CPU').realize()).numpy()
      np.testing.assert_allclose(actual,rounded_bf16(inputs)@rounded_bf16(weights).T,rtol=2e-4,atol=2e-4)

  def test_residual_projection_preserves_row_order_and_adds_bias_once(self):
    rng = np.random.default_rng(532)
    weights = rounded_bf16(rng.normal(size=(11,17)))
    bias = rng.normal(size=11).astype(np.float32)
    layer = BF16Linear(Tensor(weights).cast(dtypes.bfloat16).realize(),Tensor(bias),residual=True)
    for shape in ((17,),(1,1,17),(2,3,17)):
      inputs = rng.normal(size=shape).astype(np.float32)
      high = rounded_bf16(inputs)
      middle = rounded_bf16(inputs-high)
      low = rounded_bf16((inputs-high)-middle)
      ordinary = high@weights.T+bias
      reference = (high@weights.T+(middle@weights.T+low@weights.T))+bias
      actual = layer(Tensor(inputs)).numpy()
      np.testing.assert_allclose(actual,reference,rtol=2e-6,atol=2e-6)
      full = inputs@weights.T+bias
      self.assertLess(np.max(np.abs(actual-full)),0.01*np.max(np.abs(ordinary-full)))

  def test_unsupported_linear_is_rejected_before_any_module_replacement(self):
    for attribute in ('groups','ggml_type','packed','shard_axis','scale','weight_scale_inv'):
      with self.subTest(attribute=attribute):
        model = Transformer(config())
        original = [getattr(parent,name) for parent,name in layers(model)]
        original_weights = [layer.weight for layer in original]
        value = 2 if attribute=='groups' else 8 if attribute=='ggml_type' else 0 if attribute=='shard_axis' else Tensor.ones(1,device='CPU')
        setattr(model.output,attribute,value)  # Last selected layer: earlier layers must remain untouched.
        with self.assertRaises((ValueError,NotImplementedError)): configure_bf16_linears(model)
        self.assertTrue(all(getattr(parent,name) is layer for (parent,name),layer in zip(layers(model),original)))
        self.assertTrue(all(layer.weight is weight and weight.dtype==dtypes.float32 for layer,weight in zip(original,original_weights)))

  def test_unexpected_module_and_parameter_dtype_are_rejected_atomically(self):
    class DifferentLinear(Linear): pass
    class DifferentBlock(TransformerBlock): pass
    for kind in ('subclass','block_subclass','missing','weight_dtype','bias_dtype','sharded'):
      with self.subTest(kind=kind):
        model = Transformer(config())
        if kind=='subclass': model.output = DifferentLinear(8,16,bias=False)
        elif kind=='block_subclass': model.blk[0] = DifferentBlock(config())
        elif kind=='missing': del model.blk[0].ffn_down
        elif kind=='weight_dtype': model.output.weight = model.output.weight.half()
        elif kind=='bias_dtype': model.blk[0].attn_q.bias = model.blk[0].attn_q.bias.half()
        else: model.output.weight = model.output.weight.shard(('CPU','CPU:1'),axis=0)
        original = [getattr(parent,name,None) for parent,name in layers(model)]
        with self.assertRaises((ValueError,NotImplementedError)): configure_bf16_linears(model)
        self.assertTrue(all(getattr(parent,name,None) is layer for (parent,name),layer in zip(layers(model),original)))

  def test_small_transformer_prefill_and_decode_match_independent_rounding(self):
    candidate,reference = Transformer(config()),Transformer(config())
    state = {name:Tensor(value.numpy().copy(),device='CPU') for name,value in get_state_dict(candidate).items()}
    load_state_dict(reference,state,verbose=False)
    for parent,name in layers(reference): setattr(parent,name,ReferenceLinear(getattr(parent,name)))
    configure_bf16_linears(candidate)
    for model in (candidate,reference):
      for block in model.blk:
        block._init_state(Tensor.zeros(1,2,model.config.dim,device='CPU'))
        block.cache_kv = block.cache_kv.float().realize()
    for tokens,position in (([[1,2]],0),([[3]],2)):
      with self.subTest(position=position):
        x = Tensor(tokens,device='CPU')
        expected,actual = reference.logits(x,position).numpy(),candidate.logits(x,position).numpy()
        self.assertEqual(actual.dtype,np.float32)
        self.assertEqual(actual.shape,(1,16))
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=2e-5)
        self.assertEqual(int(actual.argmax()),int(expected.argmax()))

  def test_loader_default_and_explicit_mode_on_cpu_without_checkpoint_downloads(self):
    for precision in ('float32','bfloat16','bfloat16-residual'):
      with self.subTest(precision=precision):
        source = Transformer(config())
        source.output.weight = source.token_embd.weight
        with patch('examples.xdna_llm.Transformer.from_hf',return_value=(source,{})) as loader:
          kwargs = {'target':'CPU'} if precision=='float32' else {'target':'CPU','linear_dtype':precision}
          cpu,copy = load_models(pathlib.Path('/unused/local/checkpoint'),8,**kwargs)
        loader.assert_called_once()
        expected = dtypes.float32 if precision=='float32' else dtypes.bfloat16
        self.assertEqual(cpu.output.weight.dtype,expected)
        self.assertEqual(copy.output.weight.dtype,expected)
        self.assertEqual(cpu.token_embd.weight.dtype,dtypes.float32)
        self.assertEqual(copy.token_embd.weight.dtype,dtypes.float32)
        for model in (cpu,copy):
          if precision=='float32': self.assertIs(model.output.weight.uop,model.token_embd.weight.uop)
          else: self.assertIsNot(model.output.weight.uop,model.token_embd.weight.uop)
          for block,name in layers(model)[:-1]:
            projection = getattr(block,name)
            narrowed = precision in ('bfloat16','bfloat16-residual')
            self.assertIs(type(projection),BF16Linear if narrowed else Linear)
            self.assertEqual(projection.weight.dtype,dtypes.bfloat16 if narrowed else dtypes.float32)
            if narrowed: self.assertEqual(projection.residual,precision=='bfloat16-residual')
        for name,value in get_state_dict(cpu).items():
          other = get_state_dict(copy)[name]
          self.assertEqual(value.device,'CPU')
          self.assertEqual(other.device,'CPU')
          self.assertEqual(value.dtype,other.dtype)
          if value.dtype==dtypes.bfloat16:
            np.testing.assert_array_equal(value.bitcast(dtypes.uint16).numpy(),other.bitcast(dtypes.uint16).numpy())
          else: np.testing.assert_array_equal(value.numpy(),other.numpy())

if __name__ == '__main__': unittest.main()
