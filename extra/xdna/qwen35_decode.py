"""Greedy text generation on the raw XDNA backend using the installed Qwen3.5-2B Q4NX checkpoint."""
import argparse, hashlib, json, pathlib, time
import numpy as np
from tinygrad import Context, Tensor, TinyJit, UOp, dtypes
from tinygrad.llm.tokenizer import SimpleTokenizer
from tinygrad.nn.state import safe_load
from tinygrad.renderer.xdna_q8 import q8_gemv
from extra.xdna.q4k_weights import QWEN35_FILE_SHA256, _bf16_rne, decode_q8_row
from extra.xdna.qwen35_block import build_qwen35_block, block_step
from extra.xdna.qwen35_block_weights import load_qwen35_prefix

class Qwen35Decode:
  def __init__(self, path, token_ids, context, head_implementation):
    weights,self.prompt_embeddings = load_qwen35_prefix(path,tuple(token_ids),24)
    self.blocks = [build_qwen35_block(w,max_context=context) for w in weights]
    del weights
    state = safe_load(path)
    self.head = state['lm_head.weight']
    norm = state['model.norm.weight']
    if norm.shape!=(2048,) or norm.dtype!=dtypes.bfloat16: raise ValueError('unexpected Qwen3.5-2B final norm')
    self.gain = norm.to('CPU').float().to('XDNA').realize()
    # The final shard is shorter. All weights stay packed and resident between tokens.
    self.shards = [self.head[i:i+64].bitcast(dtypes.uint8).to('XDNA').realize() for i in range(0,self.head.shape[0],64)]

    @TinyJit
    def decode(x,pos):
      for block in self.blocks: x = block_step(block,x,pos)
      return x.realize()

    @TinyJit
    def project(hidden):
      x = (hidden.rmsnorm(eps=1e-6)*self.gain).contiguous()
      shards = tuple(q8_gemv(x,w,implementation=head_implementation) for w in self.shards)
      Tensor.realize(*shards)
      return shards

    self.decode,self.project = decode,project
    self.pos = UOp.variable('position',0,context-1)

  def embedding(self,token_id):
    tiles = self.head[token_id//32].to('CPU').numpy()
    return _bf16_rne(decode_q8_row(tiles,token_id%32))

  def step(self,embedding,position):
    return self.decode(Tensor(embedding.copy(),device='XDNA').realize(),self.pos.bind(position))

  def logits(self,x):
    with Context(DEV='XDNA'): return np.concatenate([shard.numpy() for shard in self.project(x)])

def replay(model,tokenizer,max_new_tokens,verify):
  request_start = time.perf_counter()
  for pos,e in enumerate(model.prompt_embeddings): hidden = model.step(e,pos)
  prefill_s = time.perf_counter()-request_start
  outputs,generated,head_s,decode_s,emitted = [],[],[],[],[request_start]
  for i in range(max_new_tokens):
    if i:
      start = time.perf_counter()
      hidden = model.step(model.embedding(generated[-1]),len(model.prompt_embeddings)+i-1)
      decode_s.append(time.perf_counter()-start)
    start = time.perf_counter()
    scores = model.logits(hidden)
    head_s.append(time.perf_counter()-start)
    if scores.shape!=(248320,) or not np.isfinite(scores).all(): raise ValueError('invalid NPU vocabulary scores')
    generated.append(int(np.argmax(scores)))
    emitted.append(time.perf_counter())
    if verify: outputs.append(scores)
    if tokenizer.is_end(generated[-1]): break
  return generated,outputs,{'prompt_decoder_s':prefill_s,'next_token_decoder_s':decode_s,'vocabulary_s':head_s,
                            'first_token_s':emitted[1]-request_start,'decode_step_s':np.diff(emitted[1:]).tolist(),'request_s':emitted[-1]-request_start}

def generate(path,prompt,max_new_tokens,context,verify,repeats,head_implementation):
  tokenizer = SimpleTokenizer.from_hf(path.parent,'qwen35')
  prompt_ids = tokenizer.encode(prompt)
  if not prompt_ids: raise ValueError('provide a nonempty prompt')
  if repeats<1: raise ValueError('repeats must be positive')
  required = len(prompt_ids)+max_new_tokens-1
  if context is None: context = max(8,required)
  if max_new_tokens<1 or not max(2,required)<=context<=262144: raise ValueError('token budget must be positive and fit the context')
  start = time.perf_counter()
  model = Qwen35Decode(path,prompt_ids,context,head_implementation)
  load_s = time.perf_counter()-start
  generated,outputs,first = replay(model,tokenizer,max_new_tokens,verify)
  runs = [first]
  for _ in range(1,repeats):
    ids,again,timings = replay(model,tokenizer,max_new_tokens,verify)
    if ids!=generated: raise AssertionError('greedy output changed after resetting the decoder')
    if verify:
      for a,b in zip(again,outputs,strict=True): np.testing.assert_allclose(a,b,rtol=2e-4,atol=2e-4,equal_nan=False)
    runs.append(timings)
  try: completion = tokenizer.decode(generated)
  except KeyError: completion = None  # The checkpoint exposes more logit rows than the tokenizer maps to text.
  report = {'model':'Qwen3.5-2B-NPU2','device':'XDNA','checkpoint_sha256':QWEN35_FILE_SHA256,'context':context,
            'precision':'packed Q4_K decoder, packed Q8_0 output head, FP32 arithmetic, FP16 KV cache','head':head_implementation,
            'prompt':prompt,'prompt_ids':prompt_ids,'generated_ids':generated,'completion':completion,'load_s':load_s,
            'runs':runs,'timing':'one loaded model, each request starts at position zero, first run includes compilation and JIT capture'}
  if verify:
    from extra.xdna.qwen35_decode_reference import qwen35_decode_reference
    start = time.perf_counter()
    refs = qwen35_decode_reference(path,tuple(prompt_ids+generated[:-1]),tuple(range(len(prompt_ids)-1,len(prompt_ids)+len(generated)-1)))
    checks = []
    for scores,ref,pred in zip(outputs,refs,generated,strict=True):
      error = float(np.max(abs(scores-ref)))
      best,runner_up = np.argsort(ref)[-2:][::-1]
      margin = float(ref[best]-ref[runner_up])
      if not np.isfinite(ref).all() or pred!=best or error>=0.01:
        raise AssertionError(f'greedy verification failed: NPU {pred}, FP64 {best}, max logit error {error}, top-two gap {margin}')
      checks.append({'fp64_top_id':int(best),'fp64_runner_up':int(runner_up),'fp64_top_two_gap':margin,'max_abs_logit_error':error,
                     'error_bounds_preserve_top1':2*error<margin,'logits_sha256':hashlib.sha256(scores).hexdigest()})
    report.update(verification=checks,verification_s=time.perf_counter()-start)
  return report

if __name__=='__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model',type=pathlib.Path,default=pathlib.Path.home()/'.config/flm/models/Qwen3.5-2B-NPU2/model.q4nx')
  parser.add_argument('--prompt',default='The capital of France is')
  parser.add_argument('--max-new-tokens',type=int,default=2)
  parser.add_argument('--context',type=int)
  parser.add_argument('--head',choices=('scalar','vector'),default='vector')
  parser.add_argument('--repeats',type=int,default=1,help='repeat independent requests on the loaded model')
  parser.add_argument('--verify',action='store_true',help='independently check every logit and greedy choice with a CPU FP64 forward')
  parser.add_argument('--output',type=pathlib.Path)
  args=parser.parse_args()
  if args.output and args.output.resolve()==args.model.resolve(): parser.error('checkpoint and report paths must differ')
  data=json.dumps(generate(args.model,args.prompt,args.max_new_tokens,args.context,args.verify,args.repeats,args.head),indent=2)
  if args.output: args.output.write_text(data+'\n')
  print(data)
