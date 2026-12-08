"""Verify two consecutive decode steps of the installed FLM Qwen3.5-2B checkpoint's first block.

In the Nix shell, run python -m extra.xdna.qwen35_block_bench --output /tmp/qwen35-block.json
Model loading, CPU references, state readbacks and dispatch audits run outside the timed samples.
"""
import argparse, hashlib, json, pathlib, statistics, time
from collections import Counter
from unittest.mock import patch
import numpy as np
from tinygrad import Device, Tensor, TinyJit, UOp, getenv
from extra.xdna.qwen35_block import build_qwen35_block, block_step
from extra.xdna.qwen35_block_reference import block_reference_step, dense_block_weights
from extra.xdna.qwen35_block_weights import load_qwen35_block
from extra.xdna.q4k_weights import QWEN35_FILE_SHA256

# The checkpoint tokenizer encodes the user-role chat prefix <|im_start|>user as these two consecutive tokens.
TOKEN_IDS = (248045,846)
RTOL,ATOL = 2e-4,2e-4

def compare(actual,expected,name='output'):
  assert actual.shape == expected.shape
  np.testing.assert_allclose(actual,expected,rtol=RTOL,atol=ATOL,equal_nan=False,err_msg=name)
  return float(np.max(np.abs(actual-expected)))

def check_step(block,actual,reference):
  arrays = {'output':actual,'conv_state':block.conv_state.numpy()[0],'recurrent_state':block.recurrent_state.numpy()[0]}
  return {k:compare(v,reference[k],k) for k,v in arrays.items()}

def audit(run, *, packed_projections=12, recurrent_updates=2):
  from tinygrad.runtime.ops_xdna import XDNAProgram
  raw = Device['XDNA'].raw
  original,submit,load = XDNAProgram.__call__,raw.run,raw.load
  programs,submissions,wall = Counter(),Counter(),Counter()
  by_name = {}
  count = 0
  hits,misses,load_s = 0,0,0.0
  def load_context(pdi,instructions,columns=1):
    nonlocal hits,misses,load_s
    if (pdi,instructions,columns) in raw.contexts: hits += 1
    else: misses += 1
    begin = time.perf_counter()
    load(pdi,instructions,columns)
    load_s += time.perf_counter()-begin
  def counted(*args,**kwargs):
    nonlocal count
    count += 1
    return submit(*args,**kwargs)
  def program(p,*args,**kwargs):
    start,begin = count,time.perf_counter()
    ret = original(p,*args,**kwargs)
    category = next((k for k in ('q4k_gemv','gated_delta','gemm','matvec','pointwise','window','gather') if k in p.meta),'generic')
    programs[category] += 1
    submissions[category] += count-start
    elapsed = time.perf_counter()-begin
    wall[category] += elapsed
    stats = by_name.setdefault(p.name,{'calls':0,'submits':0,'wall_s':0.0})
    stats['calls'] += 1
    stats['submits'] += count-start
    stats['wall_s'] += elapsed
    return ret
  with patch.object(raw,'run',counted),patch.object(raw,'load',load_context),patch.object(XDNAProgram,'__call__',program): run()
  if programs['q4k_gemv']!=packed_projections or submissions['q4k_gemv']!=packed_projections:
    raise AssertionError(f'expected {packed_projections} packed projections, got {submissions}')
  expected_delta = recurrent_updates if getenv('XDNA_GATED_DELTA',1) else 0
  if programs['gated_delta']!=expected_delta or submissions['gated_delta']!=expected_delta:
    raise AssertionError(f'expected {expected_delta} fused state updates, got {submissions}')
  return {'program_calls':dict(programs),'raw_submissions':dict(submissions),'audited_program_wall_s':dict(wall),
          'total_submissions':count,'context_cache_capacity':raw.context_cache,'context_cache_audit':{'hits':hits,'misses':misses,'load_s':load_s},
          'program_details':by_name}

def main():
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--model',type=pathlib.Path,default=pathlib.Path.home()/'.config/flm/models/Qwen3.5-2B-NPU2/model.q4nx')
  parser.add_argument('--device',choices=('CPU','XDNA'),default='XDNA')
  parser.add_argument('--repeats',type=int,default=3)
  parser.add_argument('--output',type=pathlib.Path)
  args = parser.parse_args()
  if args.repeats<1: parser.error('--repeats must be positive')
  if args.output and args.model.resolve()==args.output.resolve(): parser.error('checkpoint and report paths must differ')
  weights,embeddings = load_qwen35_block(args.model,TOKEN_IDS)
  dense = dense_block_weights(weights)
  conv,state = np.zeros((3,6144)),np.zeros((16,128,128))
  first = block_reference_step(dense,embeddings[0],conv,state)
  second = block_reference_step(dense,embeddings[1],first['conv_state'],first['recurrent_state'])
  isolated = block_reference_step(dense,embeddings[1],conv,state)
  without_recurrent = block_reference_step(dense,embeddings[1],first['conv_state'],state)
  without_conv = block_reference_step(dense,embeddings[1],conv,first['recurrent_state'])
  del dense
  block = build_qwen35_block(weights,device=args.device)
  a,b = (Tensor(e.copy(),device=args.device).realize() for e in embeddings)
  def step(x,pos): return block_step(block,x,pos).realize()
  full_a = step(a,0).numpy()
  errors = {'first':check_step(block,full_a,first)}
  full_b = step(b,1).numpy()
  errors['second'] = check_step(block,full_b,second)
  reset_b = step(b,0).numpy()
  errors['second_after_reset'] = check_step(block,reset_b,isolated)
  history_effects = {'both':float(np.max(np.abs(full_b-reset_b)))}
  for name,buffer,ref in (('recurrent',block.recurrent_state,without_recurrent),('convolution',block.conv_state,without_conv)):
    step(a,0)
    buffer.assign(0).realize()
    result = step(b,1).numpy()
    errors[f'second_without_{name}'] = check_step(block,result,ref)
    if np.allclose(full_b,result,rtol=RTOL,atol=ATOL): raise AssertionError(f'second token did not depend on {name} history')
    history_effects[name] = float(np.max(np.abs(full_b-result)))
  position = UOp.variable('position',0,block.config.max_context-1)
  @TinyJit
  def decode(x,pos): return step(x,pos)
  def replay():
    return decode(a,position.bind(0)).numpy(),decode(b,position.bind(1)).numpy()
  for _ in range(3):
    y0,y1 = replay()
    compare(y0,first['output'])
    compare(y1,second['output'])
  counts = audit(replay) if args.device=='XDNA' else {}
  times = []
  for _ in range(args.repeats):
    start = time.perf_counter()
    y0,y1 = replay()
    times.append(time.perf_counter()-start)
    compare(y0,first['output'])
    errors['warm_second'] = check_step(block,y1,second)
  report = {'model':'Qwen3.5-2B block 0','device':args.device,'checkpoint_sha256':QWEN35_FILE_SHA256,'token_ids':TOKEN_IDS,
            'precision':'FLM Q4_K main weights, packed on XDNA and predecoded on CPU; FP32 activations and state; FP64 CPU reference',
            'output_sha256':[hashlib.sha256(y).hexdigest() for y in (full_a,full_b,reset_b)],'rtol':RTOL,'atol':ATOL,
            'max_abs_errors':errors,'token_two_max_abs_effect_of_reset':history_effects,**counts,
            'timing':'warm two-token block replay with both FP32 outputs read back; independent pairs start at position zero',
            'wall_s':times,'median_pair_s':statistics.median(times)}
  if args.output: args.output.write_text(json.dumps(report,indent=2)+'\n')
  print(json.dumps(report,indent=2))

if __name__=='__main__': main()
