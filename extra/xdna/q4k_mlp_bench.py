"""Benchmark Qwen3.5-2B block 0's complete packed MLP on one constructed decode activation.

python -m extra.xdna.q4k_mlp_bench --implementation vector --output /tmp/xdna-q4k-mlp.json
The input models the output of post-attention normalization. Timings include the final FP32 readback.
"""
import argparse, hashlib, json, pathlib, statistics, time
from unittest.mock import patch
import numpy as np
from extra.xdna.q4k_weights import decode_q4k, load_qwen35_down, load_qwen35_gate, load_qwen35_up
from tinygrad import Device, Tensor, TinyJit
from tinygrad.renderer.xdna_q4k import q4k_gemv
from tinygrad.runtime.ops_xdna import XDNAProgram

STAGES = ('gate','up','silu_gate_times_up','down')
RTOL,ATOL = 2e-4,2e-4

def cpu_stages(packed, samples):
  """Compute both test inputs together. Expand only one matrix at a time in the verifier."""
  def dot(tiles, inputs): return (decode_q4k(tiles).astype(np.float64) @ inputs.T).T
  x = samples.astype(np.float64)
  gate,up = dot(packed[0],x),dot(packed[1],x)
  gated = (gate/(1+np.exp(-gate)))*up
  return gate,up,gated,dot(packed[2],gated)

def mlp_stages(x, gate_weight, up_weight, down_weight, implementation):
  gate = q4k_gemv(x,gate_weight,implementation=implementation)
  up = q4k_gemv(x,up_weight,implementation=implementation)
  gated = gate.silu()*up
  return gate,up,gated,q4k_gemv(gated,down_weight,implementation=implementation)

def audit_replay(replay, x, weights):
  raw,program_call = Device['XDNA'].raw,XDNAProgram.__call__
  by_weight = {int(w._buffer()._buf):name for name,w in zip(('gate','up','down'),weights)}
  seen = []
  misses,load = 0,raw.load
  def audited_load(pdi,instructions,columns=1):
    nonlocal misses
    misses += (pdi,instructions,columns) not in raw.contexts
    return load(pdi,instructions,columns)
  def program(p,*args,**kwargs):
    start = dispatch.call_count
    ret = program_call(p,*args,**kwargs)
    if 'q4k_gemv' in p.meta:
      out,activation,weight = args
      name = by_weight[int(weight)]
      if name != 'down' and int(activation) != int(x._buffer()._buf): raise AssertionError(f'{name} used a different activation buffer')
      bound = [activation,weight,out]
      views = [(a.offset,p.meta['params'][i]['buffer_size']) for a,i in zip(bound,(1,2,0))]
      calls = dispatch.call_args_list[start:]
      if len(calls) != 1 or calls[0].args[0] != [a.bo for a in bound] or calls[0].kwargs['views'] != views:
        raise AssertionError(f'{name} did not submit its three tensor views directly')
      seen.append(name)
    return ret
  with patch.object(raw,'run',wraps=raw.run) as dispatch, patch.object(raw,'load',audited_load), patch.object(XDNAProgram,'__call__',program):
    actual = replay(x,*weights).numpy()
  if sorted(seen) != ['down','gate','up']: raise AssertionError(f'expected all three packed projections, observed {seen}')
  return actual,{'projection_submissions':len(seen),'total_submissions':dispatch.call_count,
                 'context_cache_capacity':raw.context_cache,'context_cache_misses':misses,'resident_contexts_after_replay':len(raw.contexts)}

def main():
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--model',type=pathlib.Path,default=pathlib.Path.home()/'.config/flm/models/Qwen3.5-2B-NPU2/model.q4nx')
  parser.add_argument('--implementation',choices=('scalar','vector'),default='vector')
  parser.add_argument('--compare-scalar',action='store_true',help='also compare the first vector output directly against the scalar NPU kernel')
  parser.add_argument('--repeats',type=int,default=5)
  parser.add_argument('--output',type=pathlib.Path)
  args = parser.parse_args()
  if args.repeats < 1: parser.error('repeats must be positive')
  if args.compare_scalar and args.implementation != 'vector': parser.error('--compare-scalar requires the vector implementation')
  if args.output and args.output.resolve() == args.model.resolve(): parser.error('report and model paths must differ')
  packed = [load(args.model) for load in (load_qwen35_gate,load_qwen35_up,load_qwen35_down)]
  rng = np.random.default_rng(42)
  samples = np.stack([rng.standard_normal(2048,dtype=np.float32) for _ in range(2)])
  references = cpu_stages(packed,samples)
  x = Tensor(samples[0].copy(),device='XDNA').realize()
  weights = [Tensor(tiles.copy(),device='XDNA').realize() for tiles in packed]
  errors = {}
  def check(name,actual,expected):
    np.testing.assert_allclose(actual,expected,rtol=RTOL,atol=ATOL,equal_nan=False,err_msg=name)
    errors[name] = float(np.max(np.abs(actual-expected)))

  stages = mlp_stages(x,*weights,args.implementation)
  stages[-1].realize(*stages[:-1])
  for name,t,ref in zip(STAGES,stages,references): check(name,t.numpy(),ref[0])
  del stages

  @TinyJit
  def replay(a,g,u,d): return mlp_stages(a,g,u,d,args.implementation)[-1].realize()
  for i in range(3): check(f'warmup_{i}',replay(x,*weights).numpy(),references[-1][0])
  actual,counts = audit_replay(replay,x,weights)
  check('audited',actual,references[-1][0])
  times = []
  for i in range(args.repeats):
    start = time.perf_counter()
    actual = replay(x,*weights).numpy()
    times.append(time.perf_counter()-start)
    check(f'replay_{i}',actual,references[-1][0])
  digest = hashlib.sha256(actual).hexdigest()
  if args.compare_scalar:
    scalar = mlp_stages(x,*weights,'scalar')[-1].numpy()
    check('scalar_reference',scalar,references[-1][0])
    counts['scalar_comparison'] = {'max_abs_difference':float(np.max(np.abs(actual-scalar))),
                                   'different_fp32_words':int(np.count_nonzero(actual.view(np.uint32)!=scalar.view(np.uint32))),
                                   'total_outputs':len(actual),'scalar_output_sha256':hashlib.sha256(scalar).hexdigest()}
  x._buffer().host[:] = memoryview(samples[1]).cast('B')
  changed = replay(x,*weights).numpy()
  check('changed_input_same_address',changed,references[-1][1])
  if digest == hashlib.sha256(changed).hexdigest(): raise AssertionError('replay returned stale output after changing the input')
  report = {'model':'Qwen3.5-2B','block':0,'operation':'down(silu(gate(x)) * up(x))','implementation':args.implementation,
            'input':'constructed FP32 input to the MLP, seed 42','input_sha256':hashlib.sha256(samples[0]).hexdigest(),
            'packed_sha256':{name:hashlib.sha256(w).hexdigest() for name,w in zip(('gate','up','down'),packed)},
            'output_sha256':digest,'reference':'all three decoded weight matrices, FP64 dot products and SwiGLU on CPU',
            'rtol':RTOL,'atol':ATOL,'max_abs_errors':errors,**counts,'warmup_calls':3,
            'timing':'synchronous full-MLP TinyJit replay including final FP32 readback','wall_s':times,'median_s':statistics.median(times)}
  if args.output: args.output.write_text(json.dumps(report,indent=2)+'\n')
  print(json.dumps(report,indent=2))

if __name__=='__main__': main()
