"""Compare staged and direct DMA for ordinary BF16 Tensor.matmul on the XDNA NPU.

Run in the Nix shell: python -m extra.xdna.direct_gemm_bench --output /tmp/xdna-direct-gemm.json
The default shapes use the three BF16 activation terms in single-token SmolLM2 decode.
Select --case qwen35_up or --case qwen35_up_residual for the Qwen3.5-2B projection dimensions with seeded BF16 weights.
With --bf16-layer FILE, use the original Qwen3.5-2B BF16 language layer and include activation rounding and the residual sum in the timing.
The layer is bytes 1109664784 through 1134830607 (inclusive) of Qwen/Qwen3.5-2B's model.safetensors-00001-of-00001.safetensors
at revision 15852e8c16360a2fea060d615a32b45270f8a8fc. Each worker checks its SHA-256 before use.
Paired modes use the same inputs in fresh processes. Driver binding and changed-input checks run outside the timed replay.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, statistics, subprocess, sys, tempfile, time
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from examples.xdna_bench import prepare_input
from examples.xdna_llm import BF16Linear
from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.runtime.ops_xdna import XDNAPointer, XDNAProgram
from tinygrad.runtime.support.xdna import XDNABuffer

SMOL_SHAPES = {'kv':(3,576,192),'ffn_up':(3,576,1536),'ffn_down':(3,1536,576)}
SHAPES = {**SMOL_SHAPES,'qwen35_up':(1,2048,6144),'qwen35_up_residual':(3,2048,6144)}
RTOL,ATOL = 3e-4,2e-4
QWEN35_CASES = ('qwen35_up','qwen35_up_residual')
QWEN35_BF16_SHA = 'e603e29e2effc8e110dca2d2b1d20a5b9fe399ef7d4c48c289a9febb95472f5e'

def audited_replay(run,a,w,direct):
  dev = Device['XDNA']
  raw = dev.raw
  call,submit = XDNAProgram.__call__,raw.run
  programs,submissions = [],[]
  def observed(program,*args,**kwargs):
    start = len(submissions)
    result = call(program,*args,**kwargs)
    if 'gemm' in program.meta: programs.append((program.meta,[args[i] for i in program.meta['gemm']['roles']],submissions[start:]))
    return result
  def counted(bos,*args,**kwargs):
    submissions.append((tuple(bos),tuple(kwargs.get('views') or ((0,bo.size) for bo in bos))))
    return submit(bos,*args,**kwargs)
  with patch.object(XDNAProgram,'__call__',observed), patch.object(raw,'run',counted): result = run(a,w)
  if len(programs) != 1 or not submissions: raise AssertionError(f'expected one GEMM and a submission, got {len(programs)}, {len(submissions)}')
  meta,operands,projection_submits = programs[0]
  if bool(meta.get('direct_gemm')) != direct: raise AssertionError(f'compiled mode mismatch: {meta}')
  if meta['gemm']['input_dtype'] != 'bfloat16': raise AssertionError(f'expected BF16 matrix operands: {meta}')
  if any(not isinstance(p,XDNAPointer) for p in operands): raise AssertionError('projection operands lack XDNA-owned storage')
  activation,weight,out = operands
  # BF16Linear prepares the BF16 activation from a caller-supplied FP32 tensor on the device.
  if int(weight) != int(w._buffer()._buf) or (a.dtype == dtypes.bfloat16 and int(activation) != int(a._buffer()._buf)):
    raise AssertionError('projection is not reading the supplied operand storage')
  owned = tuple(p.bo for p in operands)
  if any(not isinstance(bo,XDNABuffer) or bo.device is not raw for bo in owned): raise AssertionError('A, W and C must each own an XDNA BO')
  views = tuple((p.offset,meta['params'][idx]['buffer_size']) for p,idx in zip(operands,meta['gemm']['roles']))
  if direct:
    if projection_submits != [(owned,views)]:
      actual = [([bo.handle for bo in bos],off) for bos,off in projection_submits]
      raise AssertionError(f'expected tensor BOs {[bo.handle for bo in owned]} with views {views}, observed {actual}')
  elif any(len(bos) != 2 or bos[0] not in (dev.packet_in,dev.batch_in) or bos[1] not in (dev.packet_out,dev.batch_out)
           for bos,_ in projection_submits): raise AssertionError('control submitted buffers outside the staged packet path')
  return result,{'compiled_metadata':meta,'projection_submissions':len(projection_submits),'total_submissions':len(submissions),
                 'projection_writes_returned_buffer':int(out)==int(result._buffer()._buf)}

def checkpoint_reference(x,weight,terms):
  # Evaluate the represented activation and the original FP32 activation against the same BF16 weights in FP64.
  remaining = x.copy()
  represented = np.zeros(x.shape,np.float64)
  for _ in range(terms):
    _,term = prepare_input(remaining,'bfloat16')
    represented += term
    remaining -= term
  dense = (weight.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
  start = time.perf_counter()
  refs = np.stack((represented,x.astype(np.float64))) @ dense.T
  return refs[0:1],refs[1:2],time.perf_counter()-start

def run_case(name,seed,warmup,direct,layer=None):
  m,k,n = SHAPES[name]
  a = Tensor.empty(1 if layer else m,k,device='XDNA',dtype=dtypes.float32 if layer else dtypes.bfloat16).realize()
  w = Tensor.empty(n,k,device='XDNA',dtype=dtypes.bfloat16).realize()
  storage = [t._buffer() for t in (a,w)]
  addresses = tuple(int(b._buf) for b in storage)
  rng = np.random.default_rng(seed)
  extra = {}
  def fill(changed=False):
    if layer:
      words = np.fromfile(layer,'<u2').reshape(n,k)
      if hashlib.sha256(words).hexdigest() != QWEN35_BF16_SHA: raise ValueError('expected the pinned Qwen3.5-2B BF16 MLP up projection')
      # Retain the same activation for the mutation replay, so a cached copy of the old weight must fail.
      if changed: words[0] ^= np.uint16(0x8000)
      x = np.random.default_rng(seed).standard_normal(k,dtype=np.float32)
      storage[0].host[:] = memoryview(x).cast('B')
      storage[1].host[:] = memoryview(words).cast('B')
      expected,unrounded,seconds = checkpoint_reference(x,words,m)
      if not changed: extra.update(weight_sha256=QWEN35_BF16_SHA,activation_sha256=hashlib.sha256(x).hexdigest(),cpu_reference_s=seconds)
      return expected,unrounded
    values = []
    for b,shape in zip(storage,((m,k),(n,k))):
      words,fp32 = prepare_input(rng.standard_normal(shape,dtype=np.float32)*np.float32(0.125),'bfloat16')
      b.host[:] = memoryview(words).cast('B')
      values.append(fp32)
    return values[0]@values[1].T,None
  def check(result,reference):
    np.testing.assert_allclose(result,reference,rtol=RTOL,atol=ATOL,equal_nan=False)
    return float(np.max(np.abs(result-reference)))
  @TinyJit
  def run(x,weight):
    if layer: return BF16Linear(weight,residual=m==3)(x).realize()
    return x.float().matmul(weight.float().T,dtype=dtypes.float32).realize()

  expected,unrounded = fill()
  for _ in range(warmup): check(run(a,w).numpy(),expected)
  result,audit = audited_replay(run,a,w,direct)
  check(result.numpy(),expected)
  start = time.perf_counter()
  actual = run(a,w).numpy()
  elapsed = time.perf_counter()-start
  error = check(actual,expected)
  if unrounded is not None:
    diff = actual-unrounded
    extra.update(max_abs_vs_fp32_input=float(np.abs(diff).max()),rms_vs_fp32_input=float(np.sqrt(np.square(diff).mean())))
  digest = hashlib.sha256(actual.tobytes()).hexdigest()
  expected,_ = fill(changed=True)
  changed,changed_audit = audited_replay(run,a,w,direct)
  if tuple(int(t._buffer()._buf) for t in (a,w)) != addresses: raise AssertionError('changed operands moved')
  if changed_audit != audit: raise AssertionError('changed replay used a different program or bindings')
  fresh = changed.numpy()
  changed_error = check(fresh,expected)
  changed_digest = hashlib.sha256(fresh.tobytes()).hexdigest()
  if changed_digest == digest: raise AssertionError('changed inputs gave stale output')
  return {'shape_mkn':[m,k,n],**audit,**extra,'wall_s':elapsed,
          'driver_binding':'tensor BOs in A/W/C order' if direct else 'staging BOs','max_abs_error':error,
          'changed_same_addresses_max_abs_error':changed_error,'output_sha256':[digest,changed_digest]}

def main():
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--case',choices=SHAPES,action='append')
  parser.add_argument('--bf16-layer',type=pathlib.Path,help='original Qwen3.5-2B layer 0 up-projection bytes, 6144 x 2048 little-endian BF16')
  parser.add_argument('--pairs',type=int,default=5)
  parser.add_argument('--warmup',type=int,default=3,help='untimed calls per process and shape, including eager execution and TinyJit capture')
  parser.add_argument('--seed',type=int,default=42)
  parser.add_argument('--output',type=pathlib.Path)
  parser.add_argument('--worker-result',type=pathlib.Path,help=argparse.SUPPRESS)
  args = parser.parse_args()
  if args.pairs < 1 or args.warmup < 2: parser.error('pairs must be positive and warmup at least 2')
  cases = list(dict.fromkeys(args.case or (QWEN35_CASES if args.bf16_layer else SMOL_SHAPES)))
  if args.bf16_layer and (not set(cases)<=set(QWEN35_CASES) or not args.bf16_layer.is_file() or args.bf16_layer.stat().st_size != 6144*2048*2):
    parser.error('--bf16-layer requires the original 25,165,824-byte tensor and Qwen3.5 cases')
  if args.bf16_layer and args.output and args.bf16_layer.resolve()==args.output.resolve(): parser.error('source and report paths must differ')
  if args.worker_result:
    direct = os.environ['XDNA_DIRECT_GEMM'] == '1'
    results = {name:run_case(name,args.seed if args.bf16_layer else args.seed+list(SHAPES).index(name),args.warmup,direct,args.bf16_layer)
               for name in cases}
    args.worker_result.write_text(json.dumps(results))
    return
  report = {'status':'incomplete','pairs':[],'warmup':args.warmup,'seed':args.seed,'rtol':RTOL,'atol':ATOL,
            'timing':'synchronous TinyJit replay and FP32 readback; input generation, reference, warmup and driver audits are untimed'}
  if args.bf16_layer:
    report.update(layer='Qwen3.5-2B model.language_model.layers.0.mlp.up_proj.weight',revision='15852e8c16360a2fea060d615a32b45270f8a8fc',
                  activation='identical seeded FP32 vector on all trials, rounded to one or three BF16 terms on the NPU',
                  residual_timing='includes on-device residual split, BF16 matmul, FP32 row sum and readback',
                  cpu_reference='FP64 dot using both represented and unrounded activations; cpu_reference_s times the two stacked dot products')
  def save():
    if args.output: args.output.write_text(json.dumps(report,indent=2)+'\n')
  save()
  with tempfile.TemporaryDirectory() as tmp:
    worker_result = pathlib.Path(tmp)/'result.json'
    cmd = [sys.executable,__file__,'--warmup',str(args.warmup),'--worker-result',str(worker_result),
           *(arg for name in cases for arg in ('--case',name))]
    if args.bf16_layer: cmd.extend(('--bf16-layer',str(args.bf16_layer)))
    for i in range(args.pairs):
      modes = ('staged','direct') if i%2 == 0 else ('direct','staged')
      pair = {}
      report['pairs'].append(pair)
      for mode in modes:
        env = dict(os.environ,DEV='XDNA',JIT='1',SCACHE='0',XDNA_DIRECT_GEMM=str(int(mode=='direct')))
        subprocess.run([*cmd,'--seed',str(args.seed if args.bf16_layer else args.seed+i*len(SMOL_SHAPES))],env=env,check=True)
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
