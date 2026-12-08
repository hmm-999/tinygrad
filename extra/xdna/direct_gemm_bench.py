"""Compare staged and direct DMA for ordinary BF16 Tensor.matmul on the XDNA NPU.

Run in the Nix shell: python -m extra.xdna.direct_gemm_bench --output /tmp/xdna-direct-gemm.json
The three rows represent the three BF16 activation terms in single-token SmolLM2 decode.
Paired modes use the same inputs in fresh processes. Driver binding and changed-input checks run outside the timed replay.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, statistics, subprocess, sys, tempfile, time
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from examples.xdna_bench import prepare_input
from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.runtime.ops_xdna import XDNAPointer, XDNAProgram
from tinygrad.runtime.support.xdna import XDNABuffer

SHAPES = {'kv':(3,576,192),'ffn_up':(3,576,1536),'ffn_down':(3,1536,576)}
RTOL,ATOL = 3e-4,2e-4

def audited_replay(run,a,w,direct):
  dev = Device['XDNA']
  raw = dev.raw
  call,submit = XDNAProgram.__call__,raw.run
  programs,submissions = [],[]
  def observed(program,*args,**kwargs):
    start = len(submissions)
    result = call(program,*args,**kwargs)
    if 'gemm' in program.meta: programs.append((program.meta,args[program.meta['gemm']['roles'][2]],submissions[start:]))
    return result
  def counted(bos,*args,**kwargs):
    submissions.append((tuple(bos),tuple(kwargs.get('views') or ((0,bo.size) for bo in bos))))
    return submit(bos,*args,**kwargs)
  with patch.object(XDNAProgram,'__call__',observed), patch.object(raw,'run',counted): result = run(a,w)
  if len(programs) != 1 or not submissions: raise AssertionError(f'expected one GEMM and a submission, got {len(programs)}, {len(submissions)}')
  meta,out,projection_submits = programs[0]
  if bool(meta.get('direct_gemm')) != direct: raise AssertionError(f'compiled mode mismatch: {meta}')
  if meta['gemm']['input_dtype'] != 'bfloat16': raise AssertionError(f'expected BF16 matrix operands: {meta}')
  inputs = [t._buffer() for t in (a,w)]
  if not isinstance(out,XDNAPointer): raise AssertionError('projection output lacks XDNA-owned storage')
  owned = (inputs[0].base.meta,inputs[1].base.meta,out.bo)
  if any(not isinstance(bo,XDNABuffer) or bo.device is not raw for bo in owned): raise AssertionError('A, W and C must each own an XDNA BO')
  views = tuple((addr,meta['params'][idx]['buffer_size']) for addr,idx in zip((inputs[0].offset,inputs[1].offset,out.offset),meta['gemm']['roles']))
  if direct:
    if projection_submits != [(owned,views)]:
      actual = [([bo.handle for bo in bos],off) for bos,off in projection_submits]
      raise AssertionError(f'expected tensor BOs {[bo.handle for bo in owned]} with views {views}, observed {actual}')
  elif any(len(bos) != 2 or bos[0] not in (dev.packet_in,dev.batch_in) or bos[1] not in (dev.packet_out,dev.batch_out)
           for bos,_ in projection_submits): raise AssertionError('control submitted buffers outside the staged packet path')
  return result,{'compiled_metadata':meta,'projection_submissions':len(projection_submits),'total_submissions':len(submissions),
                 'projection_writes_returned_buffer':int(out)==int(result._buffer()._buf)}

def run_case(name,seed,warmup,direct):
  m,k,n = SHAPES[name]
  a,w = [Tensor.empty(*shape,device='XDNA',dtype=dtypes.bfloat16).realize() for shape in ((m,k),(n,k))]
  storage = [t._buffer() for t in (a,w)]
  addresses = tuple(int(b._buf) for b in storage)
  rng = np.random.default_rng(seed)
  def fill():
    values = []
    for b,shape in zip(storage,((m,k),(n,k))):
      words,fp32 = prepare_input(rng.standard_normal(shape,dtype=np.float32)*np.float32(0.125),'bfloat16')
      b.host[:] = memoryview(words).cast('B')
      values.append(fp32)
    return values[0]@values[1].T
  def check(result,reference):
    np.testing.assert_allclose(result,reference,rtol=RTOL,atol=ATOL,equal_nan=False)
    return float(np.max(np.abs(result-reference)))
  @TinyJit
  def run(x,weight): return x.float().matmul(weight.float().T,dtype=dtypes.float32).realize()

  expected = fill()
  for _ in range(warmup): check(run(a,w).numpy(),expected)
  result,audit = audited_replay(run,a,w,direct)
  check(result.numpy(),expected)
  start = time.perf_counter()
  actual = run(a,w).numpy()
  elapsed = time.perf_counter()-start
  error = check(actual,expected)
  digest = hashlib.sha256(actual.tobytes()).hexdigest()
  expected = fill()
  changed,changed_audit = audited_replay(run,a,w,direct)
  if tuple(int(t._buffer()._buf) for t in (a,w)) != addresses: raise AssertionError('changed operands moved')
  if changed_audit != audit: raise AssertionError('changed replay used a different program or bindings')
  fresh = changed.numpy()
  changed_error = check(fresh,expected)
  changed_digest = hashlib.sha256(fresh.tobytes()).hexdigest()
  if changed_digest == digest: raise AssertionError('changed inputs gave stale output')
  return {'shape_mkn':[m,k,n],**audit,'wall_s':elapsed,
          'driver_binding':'tensor BOs in A/W/C order' if direct else 'staging BOs','max_abs_error':error,
          'changed_same_addresses_max_abs_error':changed_error,'output_sha256':[digest,changed_digest]}

def main():
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--case',choices=SHAPES,action='append')
  parser.add_argument('--pairs',type=int,default=5)
  parser.add_argument('--warmup',type=int,default=3,help='untimed calls per process and shape, including eager execution and TinyJit capture')
  parser.add_argument('--seed',type=int,default=42)
  parser.add_argument('--output',type=pathlib.Path)
  parser.add_argument('--worker-result',type=pathlib.Path,help=argparse.SUPPRESS)
  args = parser.parse_args()
  if args.pairs < 1 or args.warmup < 2: parser.error('pairs must be positive and warmup at least 2')
  cases = list(dict.fromkeys(args.case or SHAPES))
  if args.worker_result:
    direct = os.environ['XDNA_DIRECT_GEMM'] == '1'
    results = {name:run_case(name,args.seed+list(SHAPES).index(name),args.warmup,direct) for name in cases}
    args.worker_result.write_text(json.dumps(results))
    return
  report = {'status':'incomplete','pairs':[],'warmup':args.warmup,'seed':args.seed,'rtol':RTOL,'atol':ATOL,
            'timing':'synchronous TinyJit replay and FP32 readback; input generation, reference, warmup and driver audits are untimed'}
  def save():
    if args.output: args.output.write_text(json.dumps(report,indent=2)+'\n')
  save()
  with tempfile.TemporaryDirectory() as tmp:
    worker_result = pathlib.Path(tmp)/'result.json'
    cmd = [sys.executable,__file__,'--warmup',str(args.warmup),'--worker-result',str(worker_result),
           *(arg for name in cases for arg in ('--case',name))]
    for i in range(args.pairs):
      modes = ('staged','direct') if i%2 == 0 else ('direct','staged')
      pair = {}
      report['pairs'].append(pair)
      for mode in modes:
        env = dict(os.environ,DEV='XDNA',JIT='1',SCACHE='0',XDNA_DIRECT_GEMM=str(int(mode=='direct')))
        subprocess.run([*cmd,'--seed',str(args.seed+i*len(SHAPES))],env=env,check=True)
        pair[mode] = json.loads(worker_result.read_text())
        save()
      for name in cases:
        if pair['direct'][name]['output_sha256'] != pair['staged'][name]['output_sha256']:
          raise AssertionError(f'{name}: direct and staged output bits differ in pair {i+1}')
  report['medians_s'] = {name:{mode:statistics.median(p[mode][name]['wall_s'] for p in report['pairs']) for mode in ('staged','direct')}
                         for name in cases}
  report['status'] = 'passed'
  save()
  print(json.dumps(report['medians_s'] if args.output else report,indent=2))

if __name__ == '__main__': main()
