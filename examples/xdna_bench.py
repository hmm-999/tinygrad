"""Repeatable GEMM wall-time benchmarks with independent accuracy checks.

Defaults to XDNA float32. Select an existing backend as-is, for example
--device KFD+AMD:LLVM --input-dtype bfloat16. BF16 inputs are stored as BF16;
both operands are explicitly widened before float32 multiplication/reduction.
"""
import argparse, json, os, pathlib, statistics, time
import numpy as np
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.device import Device, renderer_name
from tinygrad.helpers import Context, DEV, Target

SHAPES = ((1,576,1536,False),(1,576,1536,True),(16,576,1536,True),
          (1,576,49152,True),(5,129,67,True),(5,2,2000,False))

def prepare_input(values:np.ndarray, input_dtype:str) -> tuple[np.ndarray,np.ndarray]:
  values = np.ascontiguousarray(values,dtype=np.float32)
  if input_dtype == 'float32': return values,values
  if input_dtype != 'bfloat16': raise ValueError('unsupported benchmark input dtype')
  bits = values.view(np.uint32)
  # Independent host round-to-nearest-even; keep NaNs as NaNs even if their
  # payload is entirely in the discarded bits. No device-side conversion.
  rounded = (bits+0x7fff+((bits>>16)&1))>>16
  words = np.where((bits&0x7fffffff)>0x7f800000,(bits>>16)|0x40,rounded).astype(np.uint16)
  return words,(words.astype(np.uint32)<<16).view(np.float32)

def upload(values:np.ndarray, device:str, input_dtype:str) -> Tensor:
  tensor = Tensor(values,device=device)
  return (tensor.bitcast(dtypes.bfloat16) if input_dtype == 'bfloat16' else tensor).realize()

def error_details(error:Exception) -> dict:
  result = {'type':type(error).__name__,'message':str(error)}
  if isinstance(error,ExceptionGroup): result['errors'] = [error_details(child) for child in error.exceptions]
  return result

def run_case(case:dict, rng, backend, device:str, input_dtype:str, warmup:int, repeats:int, rtol:float, atol:float):
  m,k,n = case['shape_mkn']
  case['stage'] = 'prepare_inputs'
  aw,a = prepare_input(rng.normal(size=(m,k)).astype(np.float32),input_dtype)
  bw,b = prepare_input(rng.normal(size=(k,n)).astype(np.float32),input_dtype)
  expected = a@b
  case['input_bytes'] = {'a':aw.nbytes,'b':bw.nbytes}
  case['stage'] = 'input_upload'
  ta = upload(aw,device,input_dtype)
  tb = (upload(bw.T.copy(),device,input_dtype).T if case['transpose_b'] else upload(bw,device,input_dtype)).realize()
  backend.synchronize()
  @TinyJit
  def run(a,b): return a.float().matmul(b.float(),dtype=dtypes.float32).realize()
  case['stage'] = 'warmup'
  start = time.perf_counter()
  for _ in range(warmup):
    run(ta,tb)
    backend.synchronize()
  case['warmup_s'] = time.perf_counter()-start
  errors = []
  for _ in range(repeats):
    case['stage'] = 'timed_replay'
    backend.synchronize()
    start = time.perf_counter()
    actual = run(ta,tb).numpy()
    backend.synchronize()
    case['samples_s'].append(time.perf_counter()-start)
    case['stage'] = 'accuracy_check'
    np.testing.assert_allclose(actual,expected,rtol=rtol,atol=atol,equal_nan=False)
    errors.append(float(np.max(np.abs(actual-expected))))
  # Fresh input after timed replay catches a stale result. Quantize it separately
  # so the CPU reference sees exactly the values stored in the chosen input dtype.
  case['stage'] = 'changed_input'
  changed_words,changed = prepare_input((a*np.float32(0.5)+np.float32(0.125)).astype(np.float32),input_dtype)
  changed_tensor = upload(changed_words,device,input_dtype)
  backend.synchronize()
  actual = run(changed_tensor,tb).numpy()
  backend.synchronize()
  np.testing.assert_allclose(actual,changed@b,rtol=rtol,atol=atol,equal_nan=False)
  case.update(median_s=statistics.median(case['samples_s']),min_s=min(case['samples_s']),max_s=max(case['samples_s']),
              max_abs_error=max(errors),changed_input_pass=True,status='passed')
  del case['stage']

def benchmark(args) -> dict:
  requested = Target.parse(args.device)
  report = {'schema_version':1,'dtype':'float32','input_dtype':args.input_dtype,'output_dtype':'float32',
            'target':args.device,'device':requested.device,'arch':requested.arch or None,
            'interface':requested.interface,'renderer':requested.renderer or None,'seed':args.seed,'warmup':args.warmup,'repeats':args.repeats,
            'timing':'warmed JIT wall time including host staging, synchronization, and readback; excludes input upload and CPU reference',
            'rtol':3e-4,'atol':2e-4,'status':'ok','cases':[]}
  def save():
    if args.output is not None: args.output.write_text(json.dumps(report,indent=2)+'\n')
  with Context(DEV=args.device):
    device = Device.canonicalize(DEV.device)
    report['device'] = device
    unavailable = None
    try:
      backend = Device[device]
      target = Device.target_for(device)
      renderer = renderer_name(type(Device.renderer_for(device)),target.device)
      report.update(arch=target.arch,interface=target.interface,renderer=renderer,
                    resolved_target=repr(target.replacedefault(renderer=renderer)))
      if target.device == 'XDNA':
        report.update(context_cache=backend.raw.context_cache,peano=os.getenv('XDNA_PEANO'),aiecc=os.getenv('XDNA_AIECC'))
    except Exception as error:
      report['status'],report['device_error'] = 'failed',error_details(error)
      unavailable = 'device initialization failed'
    rng = np.random.default_rng(args.seed)
    for m,k,n,transpose_b in SHAPES:
      case = {'shape_mkn':[m,k,n],'transpose_b':transpose_b,'samples_s':[],'status':'running'}
      report['cases'].append(case)
      if unavailable is not None:
        case.update(status='skipped',reason=unavailable)
      else:
        save()
        try: run_case(case,rng,backend,device,args.input_dtype,args.warmup,args.repeats,report['rtol'],report['atol'])
        except Exception as error:
          report['status'] = 'failed'
          case.update(status='failed',error=error_details(error))
          # Compilation and accuracy errors can leave the device usable. A failed
          # synchronization ends this run; no driver recovery or backend changes.
          try: backend.synchronize()
          except Exception as sync_error:
            case['synchronize_error'] = error_details(sync_error)
            unavailable = 'device synchronization failed after an earlier case'
      save()
      print(json.dumps(case),flush=True)
  return report

def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--repeats',type=int,default=5)
  parser.add_argument('--warmup',type=int,default=3,help='untimed calls, including compilation and JIT capture; minimum 2')
  parser.add_argument('--seed',type=int,default=42)
  parser.add_argument('--device',default='XDNA',help='full target string, e.g. XDNA or KFD+AMD:LLVM')
  parser.add_argument('--input-dtype',choices=('float32','bfloat16'),default='float32')
  parser.add_argument('--output',type=pathlib.Path,help='also save samples and accuracy results as JSON')
  args = parser.parse_args()
  if args.repeats < 1 or args.warmup < 2: parser.error('repeats must be positive and warmup must be at least 2')
  try:
    if ';' in args.device or not Target.parse(args.device).device: parser.error('--device requires one complete target')
  except (RuntimeError,ValueError) as error: parser.error(str(error))
  return int(benchmark(args)['status'] != 'ok')

if __name__ == '__main__': raise SystemExit(main())
