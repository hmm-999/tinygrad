"""Repeatable float32 XDNA GEMM wall-time benchmarks with independent accuracy checks."""
import argparse, json, os, pathlib, statistics, time
import numpy as np
from tinygrad import Tensor, TinyJit
from tinygrad.device import Device

def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--repeats',type=int,default=5)
  parser.add_argument('--warmup',type=int,default=3,help='untimed calls, including compilation and JIT capture; minimum 2')
  parser.add_argument('--seed',type=int,default=42)
  parser.add_argument('--output',type=pathlib.Path,help='also save samples and accuracy results as JSON')
  args = parser.parse_args()
  if args.repeats < 1 or args.warmup < 2: parser.error('repeats must be positive and warmup must be at least 2')
  rng = np.random.default_rng(args.seed)
  report = {'schema_version':1,'dtype':'float32','seed':args.seed,'warmup':args.warmup,'repeats':args.repeats,
            'timing':'warmed JIT wall time including host staging, synchronization, and readback; excludes input upload and CPU reference',
            'context_cache':Device['XDNA'].raw.context_cache,'peano':os.getenv('XDNA_PEANO'),'aiecc':os.getenv('XDNA_AIECC'),
            'rtol':3e-4,'atol':2e-4,'cases':[]}
  for m,k,n,transpose_b in ((1,576,1536,False),(1,576,1536,True),(16,576,1536,True),
                            (1,576,49152,True),(5,129,67,True),(5,2,2000,False)):
    a,b = rng.normal(size=(m,k)).astype(np.float32),rng.normal(size=(k,n)).astype(np.float32)
    ta = Tensor(a,device='XDNA').realize()
    tb = (Tensor(b.T.copy(),device='XDNA').T if transpose_b else Tensor(b,device='XDNA')).realize()
    expected = a@b
    @TinyJit
    def run(a,b): return (a@b).realize()
    start = time.perf_counter()
    for _ in range(args.warmup): run(ta,tb)
    warmup_s = time.perf_counter()-start
    samples,errors = [],[]
    for _ in range(args.repeats):
      start = time.perf_counter()
      actual = run(ta,tb).numpy()
      samples.append(time.perf_counter()-start)
      np.testing.assert_allclose(actual,expected,rtol=report['rtol'],atol=report['atol'],equal_nan=False)
      errors.append(float(np.max(np.abs(actual-expected))))
    # Fresh input after timed replay catches a stale result without including
    # input upload or CPU-reference computation in the benchmark samples.
    changed = (a*np.float32(0.5)+np.float32(0.125)).astype(np.float32)
    actual = run(Tensor(changed,device='XDNA').realize(),tb).numpy()
    np.testing.assert_allclose(actual,changed@b,rtol=report['rtol'],atol=report['atol'],equal_nan=False)
    case = {'shape_mkn':[m,k,n],'transpose_b':transpose_b,'warmup_s':warmup_s,'samples_s':samples,
            'median_s':statistics.median(samples),'min_s':min(samples),'max_s':max(samples),
            'max_abs_error':max(errors),'changed_input_pass':True}
    report['cases'].append(case)
    if args.output is not None: args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(case),flush=True)

if __name__ == '__main__': main()
