"""Compare raw XDNA greedy decode with CPU using the same GGUF, rendered prompt and FP32 KV cache.

From the pinned Nix shell, run with DEV=CPU HALF=0 first and DEV=XDNA HALF=0 second.
Pass the same --model, --prompt-file and --reference to both, and a separate --output JSON for each.
The prompt file contains the literal tokenizer input, including any desired chat template.
"""
import argparse, collections, hashlib, json, os, pathlib, time
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, UOp
from tinygrad.helpers import prod
from tinygrad.llm.gguf import gguf_parse, ggml_data_to_tensor
from tinygrad.llm.model import Transformer
from tinygrad.llm.tokenizer import SimpleTokenizer

def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model',type=pathlib.Path,required=True)
  parser.add_argument('--prompt-file',type=pathlib.Path,required=True)
  parser.add_argument('--reference',type=pathlib.Path,required=True,help='CPU writes an NPZ containing every logit vector, XDNA verifies it')
  parser.add_argument('--output',type=pathlib.Path,required=True)
  parser.add_argument('--tokens',type=int,default=8)
  parser.add_argument('--context',type=int,default=1024)
  parser.add_argument('--fp32-embedding',action='store_true',help='widen just the BF16 token table on CPU during loading')
  args = parser.parse_args()
  paths = (args.model,args.prompt_file,args.reference,args.output)
  if len({p.resolve() for p in paths}) != len(paths): parser.error('use separate model, prompt, reference and report files')
  target = Device.DEFAULT
  if target not in ('CPU','XDNA') or os.environ.get('HALF') != '0': parser.error('set DEV=CPU or DEV=XDNA and HALF=0')
  if args.tokens < 1 or args.context < 2: parser.error('invalid token count or context capacity')
  if target == 'XDNA' and not args.reference.is_file(): parser.error('run the CPU reference first')
  with args.model.open('rb') as f: digest = hashlib.file_digest(f,'sha256').hexdigest()
  kv,entries = gguf_parse(args.model)
  tokenizer = SimpleTokenizer.from_gguf_kv(kv)
  ids = tokenizer.encode(args.prompt_file.read_bytes().decode())
  if not ids or len(ids)+args.tokens-1 > args.context: parser.error('prompt and requested tokens must fit the context')
  key = {'sha256':digest,'prompt_ids':ids,'requested_tokens':args.tokens,'context':args.context,'kv':'float32','HALF':0}
  if args.fp32_embedding: key['embedding'] = 'fp32'
  report = dict(key,device=target,model=kv.get('general.name'),ggml_types=dict(collections.Counter(v[2] for v in entries.values())),
                status='running',phase='load',steps=[])
  def save(): args.output.write_text(json.dumps(report,indent=2)+'\n')
  save()
  try:
    reference = []
    if target == 'XDNA':
      with np.load(args.reference,allow_pickle=False) as data:
        if json.loads(str(data['settings'])) != key: raise ValueError('CPU reference used different weights, prompt or settings')
        reference = list(data['logits'])
    # Keep the normal lazy GGUF decoding expressions. Eagerly materializing all weights would time a different workload.
    model,_ = Transformer.from_gguf(args.model,args.context,realize=False)
    if args.fp32_embedding:
      raw,shape,typ = entries['token_embd.weight']
      if typ != 30: raise ValueError('the FP32 embedding control requires BF16 source embeddings')
      with Context(DEV='CPU'): embedding = ggml_data_to_tensor(raw.to('CPU'),prod(shape),typ).reshape(shape).float().contiguous().realize()
      model.token_embd.weight = embedding.to(target).realize()
    for block in model.blk:
      block._init_state(Tensor.empty(1,len(ids),device=target))
      block.cache_kv = block.cache_kv.float().realize()
    @TinyJit
    def decode(x,pos): return model.logits(x,pos).realize()
    position = 0
    for i in range(args.tokens):
      phase = ('prefill','decode_eager','decode_capture','decode_replay')[min(i,3)]
      report['phase'] = phase
      save()
      x = Tensor([ids],device=target).realize()
      start = time.perf_counter()
      logits = (model.logits(x,position) if i==0 else decode(x,UOp.variable('position',0,args.context-1).bind(position))).numpy()
      elapsed = time.perf_counter()-start
      if logits.shape[-1] != model.config.vocab_size or not np.isfinite(logits).all(): raise ValueError('invalid model logits')
      token = int(logits.argmax())
      step = {'phase':phase,'seconds':elapsed,'token':token,'text':tokenizer.decode([token])}
      report['steps'].append(step)
      if target == 'CPU': reference.append(logits.copy())
      else:
        expected = reference[i]
        step.update(cpu_token=int(expected.argmax()),max_error=float(np.abs(logits-expected).max()),greedy_match=int(expected.argmax())==token,
                    mismatched_logits=int((~np.isclose(logits,expected,rtol=2e-4,atol=2e-4)).sum()),n_logits=int(logits.size))
        np.testing.assert_allclose(logits,expected,rtol=2e-4,atol=2e-4,equal_nan=False)
        if not step['greedy_match']: raise ValueError('greedy token disagrees with CPU')
      save()
      print(phase,token,round(elapsed,3),flush=True)
      if tokenizer.is_end(token): break
      position += len(ids)
      ids = [token]
    if target == 'CPU':
      with args.reference.open('wb') as f: np.savez(f,settings=json.dumps(key),logits=np.stack(reference))
    elif len(report['steps']) != len(reference): raise ValueError('reference generated a different number of tokens')
    report['status'] = 'passed'
  except Exception as exc:
    report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    raise
  finally: save()

if __name__ == '__main__': main()
