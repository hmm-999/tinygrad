#!/usr/bin/env python3
"""Paired scalar/guarded-native BF16 GEMM benchmark. Builds only unless --run.

Use the repository Nix shell. Both modes read identical BF16 storage, retain
float32 outputs and accumulate in original K order through production _gemm.
Ordinary cases require the existing CPU tolerance (rtol3e-4, atol2e-4). Every
pair also requires identical finite bits, signed zeros and infinity signs;
NaN payload differences alone are allowed. The mixed fallback case includes
zeros, subnormals and extreme values: CPU errors are diagnostic there because
the existing scalar AIE adder itself differs from IEEE on exceptional values.

  python extra/xdna/bf16_bench.py
  python extra/xdna/bf16_bench.py --run --case decode --case fallback
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, statistics, sys, time
from types import SimpleNamespace

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Target
from tinygrad.renderer import TinyELF
from tinygrad.renderer.xdna import MAX_PACKET_BYTES, XDNACompiler, tile_program
from tinygrad.renderer.xdna_gemm import MAX_GEMM_BATCH, gemm_layout, gemm_packet_count, render_gemm, validate_gemm

CASES = {'decode':(1,576,1536),'prefill':(17,576,1536),'head':(1,576,49152),'tail':(5,129,67),'fallback':(5,129,67)}
MODES = ('scalar','native')
OUTPUT_SENTINEL = 0x7fc0a5a5  # no BF16 input or canonical arithmetic NaN has this payload

def metadata(m:int,k:int,n:int):
  meta = {'gemm':{'shape':[m,n,k],'roles':[0,1,2],'strides':[[k,1],[1,k]],'bases':[0,0],'input_dtype':'bfloat16'},
          'params':[{'buffer_size':count*width,'scalar':False,'write':i == 2}
                    for i,(count,width) in enumerate(((m*k,2),(n*k,2),(m*n,4)))],
          'size':gemm_layout((m,n,k),2)[-1],'batch':MAX_GEMM_BATCH}
  validate_gemm(meta)
  return meta

def signature(meta):
  return tuple((None,AddrSpace.GLOBAL,dtypes.float32 if p['write'] else dtypes.bfloat16,
                (p['buffer_size']//(4 if p['write'] else 2),)) for p in meta['params'])

def build(case:str,mode:str,root:pathlib.Path):
  from tinygrad.runtime.ops_xdna import unpack_kernel
  if mode not in MODES: raise ValueError('invalid BF16 benchmark mode')
  meta = metadata(*CASES[case])
  source = render_gemm(meta,native_bf16=mode == 'native')
  compiler = XDNACompiler()
  identity = hashlib.sha256(json.dumps([source,compiler.cachekey,compiler.peano,compiler.aiecc]).encode()).hexdigest()
  directory = root/f'{case}-{mode}-{identity[:12]}'
  directory.mkdir(parents=True,exist_ok=True)
  marker = directory/'manifest.json'
  files = ('kernel.xdna','kernel.pdi','insts.bin')
  try:
    cached = json.loads(marker.read_text())
    if cached['identity'] == identity and all(hashlib.sha256((directory/name).read_bytes()).hexdigest() == cached['hashes'][name] for name in files):
      return cached
  except (FileNotFoundError,KeyError,json.JSONDecodeError): pass
  marker.unlink(missing_ok=True)
  (directory/'kernel.json').write_text(source+'\n')
  (directory/'kernel.cpp').write_text(json.loads(source)['source'])
  (directory/'design.mlir').write_text(tile_program(meta['size'],meta['batch'],meta.get('output_size')))
  executable = compiler.compile(source)
  _,pdi,inst = unpack_kernel(executable)
  data = dict(zip(files,(executable,pdi,inst)))
  for name,value in data.items(): (directory/name).write_bytes(value)
  manifest = {'case':case,'mode':mode,'identity':identity,'directory':str(directory),'meta':meta,
              'signature':[{'dtype':str(dtype),'elements':shape[0]} for _,_,dtype,shape in signature(meta)],
              'compiler_cache':compiler.cachekey,'peano':compiler.peano,'aiecc':compiler.aiecc,
              'hashes':{name:hashlib.sha256(value).hexdigest() for name,value in data.items()},
              'bytes':{name:len(value) for name,value in data.items()}}
  marker.write_text(json.dumps(manifest,indent=2)+'\n')
  return manifest

def widen(bits):
  import numpy as np
  return (bits.astype(np.uint32)<<16).view(np.float32)

def errors(reference,actual):
  import numpy as np
  finite = np.isfinite(reference)&np.isfinite(actual)
  exact = reference.view(np.uint32) == actual.view(np.uint32)
  semantic = exact|(np.isnan(reference)&np.isnan(actual))
  return {'max_abs_finite':float(np.max(np.abs(reference[finite].astype(np.float64)-actual[finite].astype(np.float64)))) if finite.any() else None,
          'finite_pairs':int(finite.sum()),'bit_mismatches':int((~exact).sum()),'semantic_mismatches':int((~semantic).sum()),
          'nonfinite_class_mismatches':int(((np.isfinite(reference)!=np.isfinite(actual))|
             (np.isnan(reference)!=np.isnan(actual))|(np.isposinf(reference)!=np.isposinf(actual))|(np.isneginf(reference)!=np.isneginf(actual))).sum())}

class Inputs:
  def __init__(self,case:str):
    import numpy as np
    self.case,self.rng = case,np.random.default_rng(20261209)
    m,k,n = CASES[case]
    self.a,self.b = np.empty((m,k),np.uint16),np.empty((n,k),np.uint16)
    self.storage = np.empty(m*n+32,np.float32)
    self.output = self.storage[16:-16].reshape(m,n)
    self.change()

  def change(self):
    import numpy as np
    for array in (self.a,self.b):
      bits = self.rng.standard_normal(array.shape,dtype=np.float32).view(np.uint32)
      array[:] = ((bits+0x7fff+((bits>>16)&1))>>16).astype(np.uint16)
    if self.case == 'fallback':
      # Normal first K packet, mixed scalar-fallback middle packet, normal final
      # packet. N=67 also exercises the scalar partial-column path each time.
      self.a[0,64] = 0
      self.a[1,65] = 0x0001
      self.b[0,65] = 0x7f7f
      self.a[2,66],self.a[2,67] = 0x7f7f,0xff7f
      self.b[0,66],self.b[0,67] = 0x7f7f,0x7f7f
      self.a[3,68],self.a[4,69] = 0x0080,0x8000
      self.b[1,68],self.b[2,69] = 0x0001,0x7fc1
    with np.errstate(over='ignore',invalid='ignore',under='ignore'): self.reference = widen(self.a)@widen(self.b).T
    self.input_hashes = self.hash_inputs()

  def hash_inputs(self): return {name:hashlib.sha256(memoryview(value)).hexdigest() for name,value in (('a',self.a),('b',self.b))}

  @property
  def args(self): return self.a.ctypes.data,self.b.ctypes.data,self.output.ctypes.data

  def reset(self):
    import numpy as np
    self.storage.fill(np.float32(-12345.75))
    self.output.view(np.uint32).fill(OUTPUT_SENTINEL)

  def check(self):
    import numpy as np
    if not np.all(self.storage[:16] == -12345.75) or not np.all(self.storage[-16:] == -12345.75): raise AssertionError('output canary changed')
    if np.any(self.output.view(np.uint32) == OUTPUT_SENTINEL): raise AssertionError('unwritten output sentinel remains')
    if self.hash_inputs() != self.input_hashes: raise AssertionError('BF16 input storage changed during execution')
    if self.case != 'fallback': np.testing.assert_allclose(self.output,self.reference,rtol=3e-4,atol=2e-4,equal_nan=False)
    return errors(self.reference,self.output)

def benchmark(cases:list[str],artifacts:dict,root:pathlib.Path,warmups:int,repeats:int):
  from tinygrad.runtime.ops_xdna import XDNAProgram
  from tinygrad.runtime.support.xdna import XDNA
  results = []
  with XDNA(context_cache=2) as raw:
    dev = SimpleNamespace(raw=raw,packet_in=raw.alloc(MAX_PACKET_BYTES),packet_out=raw.alloc(MAX_PACKET_BYTES),
                          batch_in=raw.alloc(MAX_PACKET_BYTES*MAX_GEMM_BATCH),batch_out=raw.alloc(MAX_PACKET_BYTES*MAX_GEMM_BATCH))
    dispatch_count,original_run = 0,raw.run
    def counted(*args,**kwargs):
      nonlocal dispatch_count
      dispatch_count += 1
      return original_run(*args,**kwargs)
    raw.run = counted
    for case in cases:
      data = Inputs(case)
      meta = metadata(*CASES[case])
      programs = {mode:XDNAProgram(dev,TinyELF((pathlib.Path(artifacts[case][mode]['directory'])/'kernel.xdna').read_bytes(),
                                              case+'_'+mode,Target('XDNA'),signature(meta))) for mode in MODES}
      samples,outputs = {mode:[] for mode in MODES},{}
      def run(mode):
        program = programs[mode]
        data.reset()
        before = dispatch_count
        with raw.lock:
          start = time.perf_counter()
          raw.load(program.pdi,program.instructions)
          loaded = time.perf_counter()
          dispatch = program._gemm(data.args,True,10000)
          end = time.perf_counter()
        error = data.check()
        outputs[mode] = data.output.copy()
        return {'total_s':end-start,'gemm_s':end-loaded,'load_s':loaded-start,'dispatch_s':dispatch,
                'submissions':dispatch_count-before,'vs_cpu':error}
      def compare_pair():
        comparison = errors(outputs['scalar'],outputs['native'])
        if comparison['semantic_mismatches']: raise AssertionError(f'{case}: scalar/native mismatch {comparison}')
        return comparison
      for _ in range(warmups):
        for mode in MODES: run(mode)
        compare_pair()
      comparisons = []
      for repeat in range(repeats):
        for mode in (MODES if repeat%2 == 0 else MODES[::-1]): samples[mode].append(run(mode))
        comparisons.append(compare_pair())
      medians = {mode:{field:statistics.median(sample[field] for sample in values)
                      for field in ('total_s','gemm_s','load_s','dispatch_s','submissions')} for mode,values in samples.items()}
      measured_input_hashes = data.input_hashes
      data.change()
      fresh = {mode:run(mode) for mode in MODES[::-1]}
      result = {'case':case,'mkn':CASES[case],'packets':gemm_packet_count(meta['gemm']),'warmups':warmups,'repeats':repeats,
                'medians':medians,'samples':samples,'scalar_vs_native':comparisons,'fresh_inputs':fresh,'fresh_scalar_vs_native':compare_pair(),
                'input_hashes':{'measured':measured_input_hashes,'fresh':data.input_hashes},
                'context_cache':2,'validation':{'rtol':3e-4,'atol':2e-4,'cpu_tolerance_required':case != 'fallback',
                                               'pair':'exact finite bits, signed zero and infinity signs; NaN payloads ignored'}}
      results.append(result)
      (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')
      print(json.dumps(result),flush=True)
  return results

def main():
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run',action='store_true',help='explicitly run on the NPU after building')
  parser.add_argument('--case',action='append',choices=CASES)
  parser.add_argument('--artifacts',type=pathlib.Path,default=pathlib.Path('/tmp/xdna_bf16_bench_artifacts'))
  parser.add_argument('--warmups',type=int,default=3)
  parser.add_argument('--repeats',type=int,default=5)
  args = parser.parse_args()
  if args.warmups < 0 or args.repeats < 1: parser.error('warmups must be >=0 and repeats >=1')
  if not os.environ.get('XDNA_PEANO') or not os.environ.get('XDNA_AIECC'): parser.error('enter the repository Nix development shell')
  root = args.artifacts.resolve()
  cases = list(dict.fromkeys(args.case or CASES))
  artifacts = {}
  for case in cases:
    artifacts[case] = {mode:build(case,mode,root) for mode in MODES}
    print(json.dumps({'built':case,'artifacts':{mode:artifact['directory'] for mode,artifact in artifacts[case].items()}}),flush=True)
  (root/'cases.json').write_text(json.dumps(artifacts,indent=2)+'\n')
  if args.run: benchmark(cases,artifacts,root,args.warmups,args.repeats)
  else: print('Build only; NPU was not opened. Add --run to compare scalar and guarded-native BF16 GEMM.')

if __name__ == '__main__': main()
