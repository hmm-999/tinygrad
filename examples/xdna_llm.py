"""Pretrained SmolLM2 completion on XDNA, with optional full-logit CPU verification."""
import argparse, pathlib, time
import numpy as np
from tinygrad import Tensor, TinyJit, UOp, Context, dtypes
from tinygrad.helpers import fetch
from tinygrad.llm.model import Transformer
from tinygrad.llm.tokenizer import SimpleTokenizer
from tinygrad.nn.state import get_state_dict

REPOSITORY = 'HuggingFaceTB/SmolLM2-135M-Instruct'
REVISION = '12fd25f77366fa6b3b4b768ec3050bf629380bac'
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

def load_models(path:pathlib.Path, max_context:int):
  # Widen checkpoint storage once on the CPU. Inference uses float32 weights and
  # activations. Cache precision is selected separately below. Preserve tied storage.
  with Context(DEV='CPU'):
    cpu,_ = Transformer.from_hf(path,max_context,realize=True)
    converted:dict[UOp,Tensor] = {}
    for p in get_state_dict(cpu).values():
      key = p.uop
      if key not in converted: converted[key] = p.float().contiguous().realize()
      p.replace(converted[key])
  with Context(DEV='XDNA'):
    npu = Transformer(cpu.config)
    source,uploaded = get_state_dict(cpu),{}
    for name,p in get_state_dict(npu).items():
      key = source[name].uop
      if key not in uploaded: uploaded[key] = source[name].to('XDNA').realize()
      p.replace(uploaded[key])
  return cpu,npu

def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model',type=pathlib.Path,help='local checkpoint directory; otherwise download the pinned 269 MB checkpoint')
  parser.add_argument('--prompt',default='The capital of France is',help='plain completion prompt, without a chat template')
  parser.add_argument('--tokens',type=int,default=3,help='maximum number of new tokens')
  parser.add_argument('--max-context',type=int,default=1024,help='cache capacity; this example currently validates up to 1024 positions')
  parser.add_argument('--kv-dtype',choices=('float32','float16'),default='float32',help='cache storage; float32 avoids half-cache rounding drift')
  parser.add_argument('--verify',action='store_true',help='compare every full logit vector and greedy token against CPU')
  args = parser.parse_args()
  if args.tokens < 1 or not 1 <= args.max_context <= 1024: parser.error('tokens must be positive and max-context must be in [1,1024]')
  path = args.model or checkpoint()
  tok = SimpleTokenizer.from_hf(path,preset='smollm')
  tokens = tok.encode(args.prompt)
  if not tokens or len(tokens)+args.tokens-1 > args.max_context: parser.error('prompt plus decode inputs must fit max-context')
  print(f'Loading {REPOSITORY}: float32 inference, raw amdxdna, {args.kv_dtype} KV cache',flush=True)
  cpu,npu = load_models(path,args.max_context)
  max_context = npu.config.max_context
  if len(tokens)+args.tokens-1 > max_context: parser.error('prompt plus decode inputs exceed the checkpoint context capacity')
  # Initialize RoPE for the actual prefill length, then choose cache storage on
  # both devices. The shared Transformer implementation keeps its usual default.
  for model,device in ((cpu,'CPU'),(npu,'XDNA')):
    with Context(DEV=device):
      dummy = Tensor.empty(1,len(tokens),model.config.dim,device=device)
      for block in model.blk:
        block._init_state(dummy)
        block.cache_kv = block.cache_kv.cast(getattr(dtypes,args.kv_dtype)).realize()
  @TinyJit
  def decode(x,pos): return npu.logits(x,pos).realize()
  print(f'Prompt: {args.prompt!r} ({len(tokens)} tokens, context capacity {max_context})',flush=True)
  position,generated = 0,[]
  for step in range(args.tokens):
    if args.verify:
      with Context(DEV='CPU'): expected = cpu.logits(Tensor([tokens],device='CPU'),position).numpy()
    with Context(DEV='XDNA'):
      x = Tensor([tokens],device='XDNA').realize()
      start = time.perf_counter()
      logits = (npu.logits(x,position) if step == 0 else decode(x,UOp.variable('position',0,max_context-1).bind(position))).numpy()
      elapsed = time.perf_counter()-start
    if not np.isfinite(logits).all(): raise RuntimeError('non-finite model logits')
    token = int(logits.argmax())  # Tokenization and greedy token selection run on the host.
    check = ''
    if args.verify:
      # Keep the existing half-cache threshold; float32 uses a tighter bound.
      rtol,atol = (2e-4,2e-4) if args.kv_dtype == 'float32' else (1e-3,5e-3)
      np.testing.assert_allclose(logits,expected,rtol=rtol,atol=atol,equal_nan=False)
      if token != int(expected.argmax()): raise AssertionError('NPU and CPU greedy tokens differ')
      check = f', CPU logits/token PASS (max error {np.max(np.abs(logits-expected)):.4g})'
    print(f'token {step+1}: {tok.decode([token])!r}, {elapsed:.2f}s including compile/staging/readback{check}',flush=True)
    if tok.is_end(token): break
    generated.append(token)
    position += len(tokens)
    tokens = [token]
  print(f'Completion: {args.prompt+tok.decode(generated)}',flush=True)

if __name__ == '__main__': main()
