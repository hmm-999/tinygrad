"""Diagnose the actual compiled XDNA LLM graph using exact-input GEMM checks.

Requires --run. CPU references observe immutable input/output copies and never
replace model tensors or add operations to TinyJit. Full-logit failures remain
failed while generation continues on a common target-selected token stream.
Kernel/runtime errors stop immediately. All elapsed times include validation;
this is a diagnostic, not a performance benchmark. Only GEMMs are checked here.
"""
import argparse, ctypes, hashlib, json, pathlib, sys, threading, time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from unittest.mock import patch
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
if __package__ in (None,''): sys.path.insert(0,str(REPO))
from tinygrad import Context, Tensor, TinyJit, UOp, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import prod
from tinygrad.renderer.xdna_gemm import validate_gemm
from tinygrad.runtime.ops_xdna import XDNAProgram, XDNAPointer
from examples.xdna_llm import LINEAR_MODES, REPOSITORY, REVISION, checkpoint, load_models
from examples.xdna_profile import CATEGORIES
from tinygrad.llm.tokenizer import SimpleTokenizer

@dataclass
class GemmSnapshot:
  a:np.ndarray
  b:np.ndarray
  output_address:int
  output_size:int
  input_hashes:dict[str,str]
  raw_inputs:dict[str,bytes]

def snapshot_gemm(program, args) -> GemmSnapshot:
  """Bounds are relative to declared live runtime buffers; arbitrary pointers are not supported."""
  meta = program.meta
  validate_gemm(meta)
  g,params = meta['gemm'],meta['params']
  if len(args) != 3 or len(program.signature) != 3: raise ValueError('GEMM verifier argument count mismatch')
  a,b,c = g['roles']
  width = 2 if g.get('input_dtype') == 'bfloat16' else 4
  for i,((_,space,dtype,shape),p,address) in enumerate(zip(program.signature,params,args)):
    expected = dtypes.float32 if i == c or width == 4 else dtypes.bfloat16
    if space != AddrSpace.GLOBAL or dtype != expected or not all(type(d) is int and d > 0 for d in shape) or \
        prod(shape)*dtype.itemsize != p['buffer_size']: raise ValueError('GEMM verifier signature mismatch')
    if type(address) not in (int,XDNAPointer) or address <= 0 or address+p['buffer_size'] > 1 << (ctypes.sizeof(ctypes.c_void_p)*8):
      raise ValueError('GEMM verifier requires live integer buffer addresses')
    if isinstance(address,XDNAPointer) and (not address.bo.handle or address.bo.device is not program.dev.raw or address.nbytes < p['buffer_size']):
      raise ValueError('GEMM verifier requires a live XDNA view covering its operand')
  for i in (a,b):
    if max(args[i],args[c]) < min(args[i]+params[i]['buffer_size'],args[c]+params[c]['buffer_size']):
      raise ValueError('GEMM verifier rejects overlapping writable buffers')
  m,n,k = g['shape']
  axes = g.get('k_axes',[[k,g['strides'][0][1],g['strides'][1][0]]])
  shapes = ((m,*(axis[0] for axis in axes)),(*(axis[0] for axis in axes),n))
  strides = ((g['strides'][0][0],*(axis[1] for axis in axes)),(*(axis[2] for axis in axes),g['strides'][1][1]))
  # Check every span before any pointer read. The independent NumPy views below
  # do not reuse the runtime's packet packing or reduction tile enumeration.
  for role,shape,steps,base in zip((a,b),shapes,strides,g['bases']):
    end = (base+sum((d-1)*s for d,s in zip(shape,steps))+1)*width
    if end > params[role]['buffer_size']: raise ValueError('GEMM verifier view exceeds its buffer')
  raw = {name:ctypes.string_at(args[role],params[role]['buffer_size']) for name,role in (('a',a),('b',b))}
  arrays = []
  for name,shape,steps,base in zip(('a','b'),shapes,strides,g['bases']):
    view = np.ndarray(shape,dtype='<u2' if width == 2 else '<f4',buffer=raw[name],offset=base*width,
                      strides=tuple(step*width for step in steps))
    arrays.append((view.astype(np.uint32)<<16).view(np.float32) if width == 2 else view)
  return GemmSnapshot(arrays[0].reshape(m,k),arrays[1].reshape(k,n),args[c],params[c]['buffer_size'],
                      {name:hashlib.sha256(value).hexdigest() for name,value in raw.items()},raw)

def comparison(actual:np.ndarray, expected:np.ndarray, rtol:float, atol:float) -> dict:
  if actual.shape != expected.shape: raise ValueError('comparison shape mismatch')
  finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
  error = np.abs(actual.astype(np.float64)-expected.astype(np.float64))
  mismatches = int(np.count_nonzero(~np.isclose(actual,expected,rtol=rtol,atol=atol,equal_nan=False)))
  return {'status':'passed' if finite and not mismatches else 'failed','rtol':rtol,'atol':atol,'finite':finite,
          'elements':int(actual.size),'mismatches':mismatches,'max_abs_error':float(error.max()) if finite else None}

def logit_comparison(expected:np.ndarray, actual:np.ndarray) -> dict:
  result = comparison(actual,expected,2e-4,2e-4)
  if not result['finite']: raise RuntimeError('non-finite diagnostic model logits')
  result.update(cpu_token=int(expected.argmax()),actual_token=int(actual.argmax()),token_match=int(expected.argmax()) == int(actual.argmax()))
  if not result['token_match']: result['status'] = 'failed'
  def log_softmax(values):
    shifted = values.astype(np.float64)-np.max(values)
    return shifted-np.log(np.exp(shifted).sum())
  cpu_logp,actual_logp = log_softmax(expected),log_softmax(actual)
  result['kl_cpu_to_actual'] = float(np.sum(np.exp(cpu_logp)*(cpu_logp-actual_logp)))
  return result

class GemmVerifier:
  def __init__(self, path:pathlib.Path, metadata:dict):
    self.path,self.active = path,False
    self.report = {'schema_version':1,'status':'running','metadata':metadata,'phases':[],'kernels':{},
                   'scope':'independent checks cover compiled dense GEMMs at their actual input values',
                   'timing':'diagnostic wall time including CPU references and reporting; not benchmark timing'}

  def save(self):
    self.path.parent.mkdir(parents=True,exist_ok=True)
    temporary = self.path.with_suffix(self.path.suffix+'.tmp')
    temporary.write_text(json.dumps(self.report,indent=2,allow_nan=False)+'\n')
    temporary.replace(self.path)

  def record_logits(self, expected:np.ndarray, actual:np.ndarray) -> dict:
    if self.active or not self.report['phases']: raise RuntimeError('logit validation requires a completed diagnostic phase')
    check = logit_comparison(expected,actual)
    self.report['phases'][-1]['full_logits'] = check
    self.save()
    return check

  @contextmanager
  def phase(self, name:str, *, expected_gemms:int|None=None, **metadata):
    if self.active: raise RuntimeError('GEMM diagnostic phases cannot overlap')
    self.active = True
    owner = threading.get_ident()
    phase = {'name':name,**metadata,'status':'ok','gemms':[],'program_calls':{},'gemm_input_dtypes':{},
             'full_logits':{'status':'not_checked'}}
    self.report['phases'].append(phase)
    original = XDNAProgram.__call__
    @wraps(original)
    def call(program,*args,**kwargs):
      if threading.get_ident() != owner: return original(program,*args,**kwargs)
      category = next((kind for kind in CATEGORIES[:-1] if kind in program.meta),'generic')
      phase['program_calls'][category] = phase['program_calls'].get(category,0)+1
      if category != 'gemm': return original(program,*args,**kwargs)
      g = program.meta['gemm']
      dtype = g.get('input_dtype','float32')
      entry = {'status':'running','shape_mnk':g['shape'],'input_dtype':dtype}
      phase['gemms'].append(entry)
      phase['gemm_input_dtypes'][dtype] = phase['gemm_input_dtypes'].get(dtype,0)+1
      try:
        if kwargs.get('global_size',(1,1,1)) != (1,1,1) or kwargs.get('local_size',(1,1,1)) != (1,1,1):
          raise ValueError('GEMM verifier requires the normal single-tile launch')
        with program.dev.raw.lock:
          program.dev.raw.check_open()
          snapshot = snapshot_gemm(program,args)
          entry['input_hashes'] = snapshot.input_hashes
          if not np.isfinite(snapshot.a).all() or not np.isfinite(snapshot.b).all():
            raise ValueError('non-finite diagnostic GEMM inputs')
          encoded = json.dumps(program.meta,sort_keys=True).encode()
          key = hashlib.sha256(encoded+program.pdi+program.instructions).hexdigest()
          entry['kernel_key'] = key
          self.report['kernels'].setdefault(key,{'metadata':json.loads(encoded),'payload_hashes':{
            name:hashlib.sha256(data).hexdigest() for name,data in (('metadata',encoded),('pdi',program.pdi),('instructions',program.instructions))}})
          result = original(program,*args,**kwargs)
          actual = np.frombuffer(ctypes.string_at(snapshot.output_address,snapshot.output_size),dtype='<f4').reshape(g['shape'][:2])
        # NumPy work stays outside the tinygrad graph and the device lock. These
        # arrays own immutable snapshots, so later buffer reuse cannot change them.
        expected = snapshot.a@snapshot.b
        entry.update(comparison(actual,expected,3e-4,2e-4))
        if entry['status'] != 'passed':
          failure = AssertionError(f"compiled XDNA GEMM {g['shape']} failed exact-input comparison: "
                                   f"{entry['mismatches']} mismatches, max error {entry['max_abs_error']}")
          capture = self.path.with_name(f'{self.path.stem}-phase{len(self.report["phases"])}-gemm{len(phase["gemms"])}.npz')
          try:
            np.savez(capture,a=snapshot.a,b=snapshot.b,actual=actual,expected=expected,
                     raw_a=np.frombuffer(snapshot.raw_inputs['a'],dtype=np.uint8),raw_b=np.frombuffer(snapshot.raw_inputs['b'],dtype=np.uint8),
                     metadata=json.dumps(program.meta),pdi=np.frombuffer(program.pdi,dtype=np.uint8),
                     instructions=np.frombuffer(program.instructions,dtype=np.uint8))
            entry['failure_capture'] = str(capture)
          except Exception as capture_error:
            entry['capture_error'] = str(capture_error)
            failure.add_note(f'Could not save failing GEMM operands: {capture_error}')
          raise failure
        return result
      except BaseException as error:
        if entry['status'] != 'failed': entry['status'] = 'error'
        entry.update(error_type=type(error).__name__,error=str(error))
        raise
    error = None
    start = time.perf_counter()
    try:
      self.save()
      with patch.object(XDNAProgram,'__call__',call):
        yield
        if expected_gemms is not None and len(phase['gemms']) != expected_gemms:
          raise AssertionError(f'expected {expected_gemms} GEMMs, observed {len(phase["gemms"])}')
    except BaseException as exc:
      error = exc
      phase.update(status='error',error_type=type(exc).__name__,error=str(exc))
      self.report['status'] = 'error'
      raise
    finally:
      self.active = False
      phase['diagnostic_wall_s'] = time.perf_counter()-start
      try: self.save()
      except Exception as failure:
        if error is None: raise
        error.add_note(f'Could not save GEMM diagnostic: {failure}')

def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--run',action='store_true')
  parser.add_argument('--model',type=pathlib.Path)
  parser.add_argument('--prompt',default='Paris is the capital of France. Berlin is the capital of Germany. Rome is the')
  parser.add_argument('--tokens',type=int,default=8)
  parser.add_argument('--max-context',type=int,default=1024)
  parser.add_argument('--linear-dtype',choices=LINEAR_MODES,default='bfloat16')
  parser.add_argument('--report',type=pathlib.Path,default=pathlib.Path('/tmp/xdna-llm-verification.json'))
  args = parser.parse_args(argv)
  if not args.run: parser.error('pass --run to execute the NPU diagnostic')
  if args.tokens < 1 or not 1 <= args.max_context <= 1024: parser.error('invalid token count or context capacity')
  path = args.model or checkpoint()
  tok = SimpleTokenizer.from_hf(path,preset='smollm')
  tokens = tok.encode(args.prompt)
  if not tokens or len(tokens)+args.tokens-1 > args.max_context: parser.error('prompt and decode inputs must fit the context')
  verifier = GemmVerifier(args.report,{'model':REPOSITORY,'revision':REVISION,'model_path':str(path),'prompt':args.prompt,
                                      'prompt_tokens':len(tokens),'requested_tokens':args.tokens,'max_context':args.max_context,
                                      'linear_dtype':args.linear_dtype,'kv_dtype':'float32','device':'XDNA'})
  print('Diagnostic only: exact-input GEMM checks; strict full-logit failures remain failed and do not stop the token trace.',flush=True)
  try:
    verifier.save()
    cpu,actual = load_models(path,args.max_context,args.linear_dtype)
    max_context = actual.config.max_context
    if len(tokens)+args.tokens-1 > max_context: raise ValueError('inputs exceed model context capacity')
    for model,device in ((cpu,'CPU'),(actual,'XDNA')):
      with Context(DEV=device):
        dummy = Tensor.empty(1,len(tokens),model.config.dim,device=device)
        for block in model.blk:
          block._init_state(dummy)
          block.cache_kv = block.cache_kv.float().realize()
    @TinyJit
    def decode(x,pos): return actual.logits(x,pos).realize()
    position,generated = 0,[]
    for step in range(args.tokens):
      with Context(DEV='CPU'): expected = cpu.logits(Tensor([tokens],device='CPU'),position).numpy()
      with Context(DEV='XDNA'):
        x = Tensor([tokens],device='XDNA').realize()
        phase = ('prefill','decode_eager','decode_capture','decode_replay')[min(step,3)]
        with verifier.phase(phase,expected_gemms=7*len(actual.blk)+1,position=position,input_tokens=tokens.copy()):
          logits = (actual.logits(x,position) if step == 0 else decode(x,UOp.variable('position',0,max_context-1).bind(position))).numpy()
      check = verifier.record_logits(expected,logits)
      token = check['actual_token']
      print(f"{phase}: {len(verifier.report['phases'][-1]['gemms'])} GEMMs PASS; full logits {check['status']}, "
            f"max error {check['max_abs_error']:.6g}, token match {check['token_match']}, token {tok.decode([token])!r}",flush=True)
      if tok.is_end(token): break
      generated.append(token)
      position += len(tokens)
      tokens = [token]
    passed = all(phase['full_logits']['status'] == 'passed' for phase in verifier.report['phases'])
    verifier.report.update(status='passed' if passed else 'full_logits_failed',completion=args.prompt+tok.decode(generated),
                           gemm_validation='passed',full_model_validation='passed' if passed else 'failed',
                           decode_replays=sum(phase['name'] == 'decode_replay' for phase in verifier.report['phases']))
    verifier.save()
    print(f"Completion: {verifier.report['completion']}\nReport: {args.report}",flush=True)
    return 0 if passed else 2
  except BaseException as error:
    verifier.report.update(status='error',error_type=type(error).__name__,error=str(error))
    try: verifier.save()
    except Exception as failure: error.add_note(f'Could not save model diagnostic: {failure}')
    raise

if __name__ == '__main__': raise SystemExit(main())
