"""Pretrained SmolLM2 completion and device comparison, with optional full-logit CPU verification."""
import argparse, pathlib, time
from contextlib import nullcontext
import numpy as np
from tinygrad import Tensor, TinyJit, UOp, Context, dtypes
from tinygrad.helpers import fetch, Target
from tinygrad.llm.model import Linear, Transformer, TransformerBlock
from tinygrad.llm.tokenizer import SimpleTokenizer
from tinygrad.nn.state import get_state_dict

REPOSITORY = 'HuggingFaceTB/SmolLM2-135M-Instruct'
REVISION = '12fd25f77366fa6b3b4b768ec3050bf629380bac'
LINEAR_MODES = ('float32','bfloat16','bfloat16-residual')
FILES = {
  'config.json':'8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a',
  'tokenizer.json':'9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c',
  'tokenizer_config.json':'4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df',
  'model.safetensors':'5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c',
}

def checkpoint() -> pathlib.Path:
  for name,digest in FILES.items():
    path = fetch(f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}',name=name,
                 subdir=f'smollm2-135m-{REVISION}',sha256=digest)
  return path.parent

class BF16Linear:
  """Explicit BF16 storage/activation rounding, followed by FP32 multiplication and accumulation."""
  def __init__(self, weight:Tensor, bias:Tensor|None=None, *, residual:bool=False):
    if weight.dtype != dtypes.bfloat16 or (bias is not None and bias.dtype != dtypes.float32):
      raise ValueError('BF16Linear requires BF16 weights and FP32 bias')
    self.weight,self.bias,self.residual = weight,bias,residual

  def __call__(self, x:Tensor) -> Tensor:
    high = x.cast(dtypes.bfloat16).contiguous()
    if self.residual:
      remainder = x.float()-high.float()
      middle = remainder.cast(dtypes.bfloat16)
      low = (remainder-middle.float()).cast(dtypes.bfloat16)
      # Three rows fit the four-row decode tile and share its weights. Keep
      # each term's outputs contiguous for the following FP32 elementwise sum.
      rows = high.stack(middle,low,dim=0).reshape(-1,x.shape[-1]).contiguous()
      projected = rows.float().matmul(self.weight.float().T,dtype=dtypes.float32).contiguous()
      terms = projected.reshape(3,*x.shape[:-1],self.weight.shape[0])
      out = terms[0].contiguous()+(terms[1].contiguous()+terms[2].contiguous())
    else:
      out = high.float().matmul(self.weight.float().T,dtype=dtypes.float32)
    return out if self.bias is None else out+self.bias

def configure_bf16_linears(model:Transformer, *, residual:bool=False) -> int:
  # This example supports the ordinary dense Llama/SmolLM2 projections. Preflight
  # every layer before changing any module; quantized/grouped variants need their own precision policy.
  selected = []
  for block in model.blk:
    if type(block) is not TransformerBlock: raise ValueError('BF16 mode requires dense TransformerBlock layers')
    selected.extend((block,name) for name in ('attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down'))
  selected.append((model,'output'))
  for parent,name in selected:
    layer = getattr(parent,name,None)
    if type(layer) is not Linear or layer.groups != 1 or any(getattr(layer,flag) is not None for flag in
        ('ggml_type','packed','shard_axis','scale','weight_scale_inv')):
      raise ValueError(f'BF16 mode requires an ordinary, unscaled dense Linear: {name}')
    if isinstance(layer.weight.device,tuple) or layer.weight.dtype not in (dtypes.float32,dtypes.bfloat16) or \
        (layer.bias is not None and layer.bias.dtype != dtypes.float32):
      raise ValueError(f'BF16 mode requires unsharded FP32/BF16 weights and FP32 bias: {name}')
  converted:dict[UOp,Tensor] = {}
  replacements = []
  for parent,name in selected:
    layer = getattr(parent,name)
    key = layer.weight.uop
    if key not in converted: converted[key] = layer.weight.cast(dtypes.bfloat16).contiguous().realize()
    replacements.append((parent,name,BF16Linear(converted[key],layer.bias,residual=residual)))
  # Assign new tensors instead of mutating the tied output/embedding Tensor.
  # Embeddings and normalization retain FP32 storage and arithmetic.
  for parent,name,layer in replacements: setattr(parent,name,layer)
  return len(replacements)

def load_models(path:pathlib.Path, max_context:int, linear_dtype:str='float32', target:str='XDNA'):
  if linear_dtype not in LINEAR_MODES: raise ValueError('unsupported linear dtype')
  device = Target.parse(target).device
  # Widen checkpoint storage once on the CPU, preserving tied storage. FP32 is
  # the default; the explicit BF16 mode narrows only projection weights/inputs.
  with Context(DEV='CPU'):
    cpu,_ = Transformer.from_hf(path,max_context,realize=True)
    converted:dict[UOp,Tensor] = {}
    for p in get_state_dict(cpu).values():
      key = p.uop
      if key not in converted: converted[key] = p.float().contiguous().realize()
      p.replace(converted[key])
    if linear_dtype != 'float32': configure_bf16_linears(cpu,residual=linear_dtype == 'bfloat16-residual')
  with Context(DEV=target):
    actual = Transformer(cpu.config)
    source,uploaded = get_state_dict(cpu),{}
    for name,p in get_state_dict(actual).items():
      key = source[name].uop
      if key not in uploaded: uploaded[key] = source[name].to(device).realize()
      p.replace(uploaded[key])
    # Weights are already BF16 here: upload the CPU-rounded bytes only once.
    if linear_dtype != 'float32': configure_bf16_linears(actual,residual=linear_dtype == 'bfloat16-residual')
  return cpu,actual

def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model',type=pathlib.Path,help='local checkpoint directory; otherwise download the pinned 269 MB checkpoint')
  parser.add_argument('--prompt',default='The capital of France is',help='plain completion prompt, without a chat template')
  parser.add_argument('--tokens',type=int,default=3,help='maximum number of new tokens')
  parser.add_argument('--max-context',type=int,default=1024,help='cache capacity; this example currently validates up to 1024 positions')
  parser.add_argument('--kv-dtype',choices=('float32','float16'),default='float32',help='cache storage; float32 avoids half-cache rounding drift')
  parser.add_argument('--linear-dtype',choices=LINEAR_MODES,default='float32',
                      help='projection precision; bfloat16-residual uses three BF16 activation terms with FP32 accumulation')
  parser.add_argument('--device',default='XDNA',help="tinygrad target, e.g. XDNA or KFD+AMD:LLVM; uses the existing backend unchanged")
  parser.add_argument('--verify',action='store_true',help='compare every full logit vector and greedy token against CPU')
  parser.add_argument('--profile',nargs='?',type=pathlib.Path,const=pathlib.Path('xdna-profile.json'),metavar='JSON',
                      help='save per-phase host timings and validation as JSON; XDNA also includes raw-runtime breakdowns')
  parser.add_argument('--profile-packing',action='store_true',help='include separate BF16 activation and weight packing timings in the XDNA profile')
  args = parser.parse_args()
  if args.tokens < 1 or not 1 <= args.max_context <= 1024: parser.error('tokens must be positive and max-context must be in [1,1024]')
  device = Target.parse(args.device).device
  if args.profile_packing and (args.profile is None or device != 'XDNA'): parser.error('--profile-packing requires --profile and the XDNA device')
  if device not in ('XDNA','AMD','CPU'): parser.error('this comparison supports XDNA, AMD, or CPU targets')
  path = args.model or checkpoint()
  tok = SimpleTokenizer.from_hf(path,preset='smollm')
  tokens = tok.encode(args.prompt)
  if not tokens or len(tokens)+args.tokens-1 > args.max_context: parser.error('prompt plus decode inputs must fit max-context')
  print(f'Loading {REPOSITORY}: {args.device}, {args.linear_dtype} projections, FP32 accumulation, {args.kv_dtype} KV cache',flush=True)
  cpu,actual = load_models(path,args.max_context,args.linear_dtype,args.device)
  max_context = actual.config.max_context
  if len(tokens)+args.tokens-1 > max_context: parser.error('prompt plus decode inputs exceed the checkpoint context capacity')
  # Initialize RoPE for the actual prefill length, then choose cache storage on
  # both devices. The shared Transformer implementation keeps its usual default.
  for model,target in ((cpu,'CPU'),(actual,args.device)):
    with Context(DEV=target):
      dummy = Tensor.empty(1,len(tokens),model.config.dim,device=Target.parse(target).device)
      for block in model.blk:
        block._init_state(dummy)
        block.cache_kv = block.cache_kv.cast(getattr(dtypes,args.kv_dtype)).realize()
  @TinyJit
  def decode(x,pos): return actual.logits(x,pos).realize()
  profile = None
  if args.profile is not None:
    from examples.xdna_profile import XDNAProfile
    from tinygrad.device import Device
    from tinygrad.helpers import getenv
    with Context(DEV=args.device):
      dev = Device[device]
      hardware = {'device':device,'target':args.device,'arch':getattr(dev,'arch',None),
                  'renderer':type(dev.renderer).__name__,'interface':type(dev.iface).__name__ if hasattr(dev,'iface') else None}
      if device == 'XDNA':
        from tinygrad.helpers import XDNA_DIRECT_GEMM
        from tinygrad.renderer.xdna import XDNA_MATVEC
        from tinygrad.runtime.ops_xdna import XDNA_BF16_PANELS
        hardware.update(context_cache=dev.raw.context_cache,requested_gemm_mode=getenv('XDNA_GEMM_MODE','scalar'),
                        prefix_matvec=bool(XDNA_MATVEC),bf16_panels=bool(XDNA_BF16_PANELS),direct_gemm=bool(XDNA_DIRECT_GEMM))
    profile = XDNAProfile(args.profile,{'model':REPOSITORY,'revision':REVISION,'model_path':str(path), **hardware,
                                      'max_context':max_context,'kv_dtype':args.kv_dtype,'prompt_tokens':len(tokens),
                                      'prompt':args.prompt,'linear_dtype':args.linear_dtype,'accumulation_dtype':'float32',
                                      'requested_tokens':args.tokens,'verify':args.verify,
                                      'bf16_linear_count':sum(isinstance(layer,BF16Linear) for block in actual.blk for layer in vars(block).values())+
                                                          int(isinstance(actual.output,BF16Linear))},profile_packing=args.profile_packing)
  print(f'Prompt: {args.prompt!r} ({len(tokens)} tokens, context capacity {max_context})',flush=True)
  position,generated = 0,[]
  for step in range(args.tokens):
    if args.verify:
      with Context(DEV='CPU'): expected = cpu.logits(Tensor([tokens],device='CPU'),position).numpy()
    with Context(DEV=args.device):
      x = Tensor([tokens],device=device).realize()
      phase = ('prefill','decode_eager','decode_capture','decode_replay')[min(step,3)]
      with profile.phase(phase,token_index=step+1,position=position,input_tokens=len(tokens)) if profile is not None else nullcontext():
        start = time.perf_counter()
        logits = (actual.logits(x,position) if step == 0 else decode(x,UOp.variable('position',0,max_context-1).bind(position))).numpy()
        elapsed = time.perf_counter()-start
    check = ''
    # Keep CPU validation outside the timed phase, and record its outcome separately.
    rtol,atol = ((2e-4,2e-4) if args.kv_dtype == 'float32' else (1e-3,5e-3)) if args.verify else (None,None)
    max_error,token_match = None,None
    try:
      if not np.isfinite(logits).all(): raise RuntimeError('non-finite model logits')
      token = int(logits.argmax())  # Tokenization and greedy token selection run on the host.
      if args.verify:
        max_error = float(np.max(np.abs(logits-expected)))
        if not np.isfinite(max_error): max_error = None
        token_match = token == int(expected.argmax())
        np.testing.assert_allclose(logits,expected,rtol=rtol,atol=atol,equal_nan=False)
        if not token_match: raise AssertionError(f'{device} and CPU greedy tokens differ')
        check = f', CPU logits/token PASS (max error {max_error:.4g})'
    except BaseException as error:
      if profile is not None:
        profile.record_validation('failed',rtol=rtol,atol=atol,max_error=max_error,token_match=token_match,error=error)
      raise
    if profile is not None and args.verify:
      profile.record_validation('passed',rtol=rtol,atol=atol,max_error=max_error,token_match=token_match)
    print(f'token {step+1}: {tok.decode([token])!r}, {elapsed:.2f}s including compile/staging/readback{check}',flush=True)
    if tok.is_end(token): break
    generated.append(token)
    position += len(tokens)
    tokens = [token]
  print(f'Completion: {args.prompt+tok.decode(generated)}',flush=True)

if __name__ == '__main__': main()
