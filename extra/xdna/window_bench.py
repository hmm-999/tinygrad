#!/usr/bin/env python3
"""Compare one-window and sixteen-window XDNA dispatch with identical arithmetic.

Build only by default; --run explicitly opens the NPU. Run in the Nix shell:
  python extra/xdna/window_bench.py
  python extra/xdna/window_bench.py --run

The attention case reduces all 1024 tokens per output on the NPU. The KV case
updates 17 tokens in a 1024-token cache, checking untouched cache bytes too.
Compilation uses the production renderer/compiler; execution uses its raw
driver and _window packing/scattering. NumPy supplies independent references.
"""
from __future__ import annotations
import argparse, copy, hashlib, inspect, json, os, pathlib, statistics, sys, time
from types import SimpleNamespace

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Context, Target
from tinygrad.renderer.xdna import MAX_PACKET_BYTES, XDNACompiler, XDNARenderer, tile_program
from tinygrad.renderer.xdna_window import MAX_WINDOW_BATCH, window_steps
from tinygrad.uop.ops import Ops, UOp, graph_rewrite
from tinygrad.uop.weak import pm_cast_const

CAPACITY, CHANNELS, HEADS, KV_HEADS, TOKENS = 1024,64,9,3,17
CASES = ('attention','kv')

def kernel_uops(case:str) -> list[UOp]:
  """Explicit loop order, with scalar arithmetic and all reduction iterations."""
  if case == 'kv':
    out,inp = [UOp.param(i,dtypes.float32,(2*KV_HEADS*n*CHANNELS,)) for i,n in enumerate((CAPACITY,TOKENS))]
    pos = UOp.variable('position',0,CAPACITY-TOKENS,dtypes.int32).param_like(2)
    kv,head,token,channel = ranges = [UOp.range(n,i,dtype=dtypes.int32) for i,n in enumerate((2,KV_HEADS,TOKENS,CHANNELS))]
    oi = out.index((kv*KV_HEADS+head)*CAPACITY*CHANNELS+(pos+token)*CHANNELS+channel)
    ii = inp.index(((kv*KV_HEADS+head)*TOKENS+token)*CHANNELS+channel)
    store = oi.store(ii.load())
    ordered = [out,inp,pos,*ranges,store,*[store.end(r) for r in reversed(ranges)]]
  elif case == 'attention':
    out,scores,cache = [UOp.param(i,dtypes.float32,(n,)) for i,n in enumerate((HEADS*CHANNELS,HEADS*CAPACITY,2*KV_HEADS*CAPACITY*CHANNELS))]
    pos = UOp.variable('position',0,CAPACITY-1,dtypes.int32).param_like(3)
    h,d,t = [UOp.range(n,i,dtype=dtypes.int32) for i,n in enumerate((HEADS,CHANNELS,pos+1))]
    acc = UOp.param(4,dtypes.float32,(1,),addrspace=AddrSpace.REG).replace(op=Ops.BUFFER)
    ai = acc.index(0)
    init = ai.store(0.)
    # The quotient is nonnegative; TRUNCDIV is the corresponding C operation.
    head = (h//(HEADS//KV_HEADS)).replace(op=Ops.TRUNCDIV)
    si = scores.index(h*CAPACITY+t)
    ci = cache.index(KV_HEADS*CAPACITY*CHANNELS+head*CAPACITY*CHANNELS+t*CHANNELS+d)
    update = ai.store(ai.load()+si.load()*ci.load())
    end = update.end(t)
    store = out.index(h*CHANNELS+d).store(acc.after(end).index(0).load())
    ordered = [out,scores,cache,pos,acc,h,d,init,t,update,end,store,store.end(d),store.end(h)]
  else: raise ValueError(f'unknown window benchmark case {case}')
  # Materialize address/ALU dependencies without changing the explicit lexical
  # control-flow order. No optimizer is allowed to split or reassociate the sum.
  result,seen = [],set()
  def visit(u):
    if u in seen: return
    for source in u.src: visit(source)
    seen.add(u)
    result.append(u)
  for u in graph_rewrite(UOp.sink(*ordered),pm_cast_const,walk=True).src: visit(u)
  return result

def render_case(case:str) -> tuple[dict,list[UOp]]:
  uops = kernel_uops(case)
  renderer = XDNARenderer(Target('XDNA'))
  # This benchmark compares batching in the general window kernel.
  with Context(XDNA_MATVEC=0): spec = json.loads(renderer.render(uops))
  if 'window' not in spec: raise RuntimeError(f'{case} did not render as a window kernel')
  return spec,[u for u in uops if u.op is Ops.PARAM]

def build(case:str,spec:dict,batch:int,root:pathlib.Path) -> dict:
  from tinygrad.runtime.ops_xdna import unpack_kernel
  compiler = XDNACompiler()
  production_batch = spec['batch']
  spec = {**spec,'batch':batch}
  source = json.dumps(spec,sort_keys=True)
  compiler_source = inspect.getsource(XDNACompiler.compile)
  identity = hashlib.sha256(json.dumps([source,compiler.cachekey,compiler.peano,compiler.aiecc,compiler_source]).encode()).hexdigest()
  directory = root/f'{case}-batch{batch}-{identity[:12]}'
  directory.mkdir(parents=True,exist_ok=True)
  marker = directory/'manifest.json'
  files = ('kernel.xdna','kernel.pdi','insts.bin')
  try:
    cached = json.loads(marker.read_text())
    if cached['identity'] == identity and all(hashlib.sha256((directory/name).read_bytes()).hexdigest() == cached['hashes'][name] for name in files):
      return {**cached,'production_batch':production_batch}
  except (FileNotFoundError,KeyError,json.JSONDecodeError): pass
  marker.unlink(missing_ok=True)
  (directory/'kernel.json').write_text(source+'\n')
  (directory/'kernel.c').write_text(spec['source'])
  (directory/'design.mlir').write_text(tile_program(spec['size'],batch))
  executable = compiler.compile(source)
  meta,pdi,inst = unpack_kernel(executable)
  data = dict(zip(files,(executable,pdi,inst)))
  for name,value in data.items(): (directory/name).write_bytes(value)
  manifest = {'case':case,'batch':batch,'production_batch':production_batch,'identity':identity,'directory':str(directory),'meta':meta,
              'compiler_cache':compiler.cachekey,'peano':compiler.peano,'aiecc':compiler.aiecc,
              'compiler_sha256':hashlib.sha256(compiler_source.encode()).hexdigest(),
              'hashes':{name:hashlib.sha256(value).hexdigest() for name,value in data.items()},
              'bytes':{name:len(value) for name,value in data.items()}}
  marker.write_text(json.dumps(manifest,indent=2)+'\n')
  return manifest

class Inputs:
  def __init__(self,case:str):
    import numpy as np
    self.case,self.rng = case,np.random.default_rng(20261208)
    out_shape = (HEADS,CHANNELS) if case == 'attention' else (2,KV_HEADS,CAPACITY,CHANNELS)
    self.storage = np.empty(int(np.prod(out_shape))+32,dtype=np.float32)
    self.output = self.storage[16:-16].reshape(out_shape)
    self.baseline = np.arange(self.output.size,dtype=np.float32).reshape(out_shape)*np.float32(0.001)
    self.arrays = [self.output]
    if case == 'attention': self.arrays += [np.empty((HEADS,CAPACITY),np.float32),np.empty((2,KV_HEADS,CAPACITY,CHANNELS),np.float32)]
    else: self.arrays += [np.empty((2,KV_HEADS,TOKENS,CHANNELS),np.float32)]
    self.change()

  def change(self,fresh=False):
    import numpy as np
    for array in self.arrays[1:]: array[:] = self.rng.standard_normal(array.shape,dtype=np.float32)
    if self.case == 'attention':
      self.position = 336 if fresh else CAPACITY-1
      scores,cache = self.arrays[1:]
      scores /= np.float32(CAPACITY**0.5)
      length = self.position+1
      self.reference = np.stack([scores[h,:length]@cache[1,h//(HEADS//KV_HEADS),:length,:] for h in range(HEADS)])
    else:
      self.position = CAPACITY-TOKENS if fresh else 333
      self.reference = self.baseline.copy()
      self.reference[:,:,self.position:self.position+TOKENS,:] = self.arrays[1]

  @property
  def args(self): return tuple(array.ctypes.data for array in self.arrays)+(self.position,)

  def reset(self):
    import numpy as np
    self.storage.fill(np.float32(-12345.75))
    if self.case == 'attention': self.output.fill(np.nan)
    else: self.output[:] = self.baseline

  def check(self):
    import numpy as np
    if self.case == 'attention': np.testing.assert_allclose(self.output,self.reference,rtol=3e-4,atol=2e-4,equal_nan=False)
    else: np.testing.assert_array_equal(self.output,self.reference)
    if not np.all(self.storage[:16] == -12345.75) or not np.all(self.storage[-16:] == -12345.75): raise AssertionError('output canary changed')
    return float(np.max(np.abs(self.output.astype(np.float64)-self.reference.astype(np.float64))))

def benchmark(cases:list[str],artifacts:dict,params:dict,root:pathlib.Path,warmups:int,repeats:int) -> list[dict]:
  from tinygrad.runtime.ops_xdna import XDNAProgram
  from tinygrad.runtime.support.xdna import XDNA
  results = []
  with XDNA(context_cache=2) as raw:
    dev = SimpleNamespace(raw=raw,packet_in=raw.alloc(MAX_PACKET_BYTES),packet_out=raw.alloc(MAX_PACKET_BYTES),
                          batch_in=raw.alloc(MAX_PACKET_BYTES*MAX_WINDOW_BATCH),batch_out=raw.alloc(MAX_PACKET_BYTES*MAX_WINDOW_BATCH))
    dispatch_count,original_run = 0,raw.run
    def counted(*args,**kwargs):
      nonlocal dispatch_count
      dispatch_count += 1
      return original_run(*args,**kwargs)
    raw.run = counted
    for case in cases:
      data = Inputs(case)
      signature = tuple((None,u.addrspace,u.dtype,u._shape) for u in params[case])
      programs = {batch:SimpleNamespace(meta=artifacts[case][batch]['meta'],dev=dev,signature=signature) for batch in (1,16)}
      payloads = {batch:tuple((pathlib.Path(artifacts[case][batch]['directory'])/name).read_bytes() for name in ('kernel.pdi','insts.bin'))
                  for batch in (1,16)}
      samples = {batch:[] for batch in (1,16)}
      def run(batch):
        data.reset()
        before = dispatch_count
        with raw.lock:
          start = time.perf_counter()
          raw.load(*payloads[batch])
          loaded = time.perf_counter()
          dispatch = XDNAProgram._window(programs[batch],data.args,True,10000)
          end = time.perf_counter()
        error = data.check()
        return {'total_s':end-start,'window_s':end-loaded,'load_s':loaded-start,'dispatch_s':dispatch,
                'submissions':dispatch_count-before,'max_abs_vs_cpu':error}
      for _ in range(warmups):
        for batch in (1,16): run(batch)
      for repeat in range(repeats):
        for batch in ((1,16) if repeat%2 == 0 else (16,1)): samples[batch].append(run(batch))
      windows = len(list(window_steps(programs[1].meta,data.args)))
      medians = {batch:{field:statistics.median(sample[field] for sample in values) for field in values[0]}
                 for batch,values in samples.items()}
      # Reuse all input addresses and programs with changed values AND a changed
      # symbolic position after timing, then validate both modes independently.
      data.change(fresh=True)
      fresh = {batch:run(batch) for batch in (16,1)}
      result = {'case':case,'windows':windows,'warmups':warmups,'repeats':repeats,'medians':medians,'samples':samples,
                'fresh_inputs':fresh,'context_cache':2,'production_batch':artifacts[case][1]['production_batch'],
                'validation':'exact copy' if case == 'kv' else {'rtol':3e-4,'atol':2e-4}}
      results.append(result)
      (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')
      print(json.dumps(result),flush=True)
  return results

def main():
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run',action='store_true',help='explicitly run on the NPU after building')
  parser.add_argument('--case',action='append',choices=CASES)
  parser.add_argument('--artifacts',type=pathlib.Path,default=pathlib.Path('/tmp/xdna_window_bench_artifacts'))
  parser.add_argument('--warmups',type=int,default=3)
  parser.add_argument('--repeats',type=int,default=5)
  args = parser.parse_args()
  if args.warmups < 0 or args.repeats < 1: parser.error('warmups must be >=0 and repeats >=1')
  if not os.environ.get('XDNA_PEANO') or not os.environ.get('XDNA_AIECC'): parser.error('enter the repository Nix development shell')
  root = args.artifacts.resolve()
  cases = list(dict.fromkeys(args.case or CASES))
  artifacts,params = {},{}
  for case in cases:
    spec,params[case] = render_case(case)
    artifacts[case] = {batch:build(case,copy.deepcopy(spec),batch,root) for batch in (1,16)}
    print(json.dumps({'built':case,'packet_bytes':spec['size'],'axes':spec['window']['axes'],'production_batch':spec['batch'],
                      'artifacts':{batch:artifact['directory'] for batch,artifact in artifacts[case].items()}}),flush=True)
  (root/'cases.json').write_text(json.dumps(artifacts,indent=2)+'\n')
  if args.run: benchmark(cases,artifacts,params,root,args.warmups,args.repeats)
  else: print('Build only; NPU was not opened. Add --run to measure window batching.')

if __name__ == '__main__': main()
