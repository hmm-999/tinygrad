#!/usr/bin/env python3
"""Experimental AIE2P vector GEMM comparison. Builds only unless --run is explicit.

Run from the tinygrad Nix shell. Build artifacts and timings default to /tmp.
  python extra/xdna/vector_bench.py
  python extra/xdna/vector_bench.py --run --case decode

The vector candidate is experimental: safe BF16 decomposition is not promised
to match the scalar FP32 multiply bit for bit. Repository defaults are unchanged.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, statistics, subprocess, sys, time
from types import SimpleNamespace

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from tinygrad.renderer.xdna import MAX_PACKET_BYTES, tile_program
from tinygrad.renderer.xdna_gemm import MAX_GEMM_BATCH, gemm_input_itemsize, gemm_layout, gemm_packet_count, render_gemm, validate_gemm

CASES = {'decode':(1,576,1536), 'prefill':(16,576,1536), 'head':(1,576,49152), 'tail':(5,129,67)}
FLAGS = ['--target=aie2p-none-unknown-elf','-O2','-c','-ffreestanding','-fno-builtin','-fno-math-errno',
         '-fno-unroll-loops','-fwrapv','-ffp-contract=off','-fstack-usage','-Werror']

def metadata(m:int,k:int,n:int) -> dict:
  meta = {'gemm':{'shape':[m,n,k], 'roles':[0,1,2], 'strides':[[k,1],[n,1]], 'bases':[0,0]},
          'params':[{'buffer_size':count*4,'scalar':False,'write':i==2} for i,count in enumerate((m*k,k*n,m*n))],
          'size':gemm_layout((m,n,k))[-1], 'batch':MAX_GEMM_BATCH}
  validate_gemm(meta)
  return meta

def vector_source(meta:dict) -> str:
  if gemm_input_itemsize(meta['gemm']) != 4: raise ValueError('FP32 vector experiment requires float32 GEMM storage')
  tm,tn,tk,aoff,boff,size = gemm_layout(meta['gemm']['shape'])
  scalar = f'''for (unsigned int k=0; k<header[2]; k++)
    for (unsigned int m=0; m<header[0]; m++)
      for (unsigned int n=0; n<header[1]; n++)
        accumulator[m*{tn}+n] += a[m*{tk}+k]*b[k*{tn}+n];'''
  vector = f'''if (header[1] == 32) {{
    for (unsigned int k=0; k<header[2]; k++) {{
      v32float bv = *(const v32float*)(b+k*{tn});
      for (unsigned int m=0; m<header[0]; m++) {{
        v16float a16 = broadcast_to_v16float(a[m*{tk}+k]);
        v32float av = concat(a16,a16);
        v32accfloat product = mul_elem_32_accuracy_safe(av,bv,0);
        v32accfloat previous = (v32accfloat)*(const v32float*)(accumulator+m*{tn});
        *(v32float*)(accumulator+m*{tn}) = (v32float)add(previous,product);
      }}
    }}
  }} else {{
    {scalar}
  }}'''
  return f'''#include <aie2pintrin.h>
static float accumulator[{tm*tn}] __attribute__((aligned(64)));
extern "C" void tinygrad_kernel(const unsigned char *in, unsigned char *out) {{
  const unsigned int *header = (const unsigned int*)in;
  const float *a = (const float*)(in+{aoff}), *b = (const float*)(in+{boff});
  if (header[3]) for (int i=0; i<{tm*tn}; i++) accumulator[i]=0.0f;
  {vector if tn == 32 else scalar}
  for (unsigned int i=0; i<{size}; i++) out[i]=0;
  for (unsigned int m=0; m<header[0]; m++)
    for (unsigned int n=0; n<header[1]; n++) ((float*)out)[m*{tn}+n]=accumulator[m*{tn}+n];
}}
'''

def build(meta:dict,mode:str,root:pathlib.Path,peano:str,aiecc:str) -> dict:
  validate_gemm(meta)
  if gemm_input_itemsize(meta['gemm']) != 4: raise ValueError('FP32 vector experiment requires float32 GEMM storage')
  if mode not in ('scalar','vector'): raise ValueError('mode must be scalar or vector')
  source = json.loads(render_gemm(meta))['source'] if mode == 'scalar' else vector_source(meta)
  design = tile_program(meta['size'],meta['batch'])
  fingerprint = hashlib.sha256(json.dumps([source,design,peano,aiecc,FLAGS]).encode()).hexdigest()
  tm,tn,tk,*_ = gemm_layout(meta['gemm']['shape'])
  directory = root/f'{mode}-{tm}x{tn}x{tk}-{fingerprint[:12]}'
  directory.mkdir(parents=True,exist_ok=True)
  filename = 'kernel.c' if mode == 'scalar' else 'kernel.cpp'
  (directory/filename).write_text(source)
  (directory/'design.mlir').write_text(design)
  commands = [[str(pathlib.Path(peano)/'bin'/('clang' if mode == 'scalar' else 'clang++')),*FLAGS,filename,'-o','kernel.o'],
              [aiecc,'design.mlir','--peano='+peano,'--get-pdi','--get-npu-insts','--pdi-name=kernel.pdi',
               '--npu-insts-name=insts.bin','--output-dir='+str(directory)]]
  manifest = {'mode':mode,'layout':list(gemm_layout(meta['gemm']['shape'])),'batch':meta['batch'],
              'fingerprint':fingerprint,'commands':commands,'directory':str(directory)}
  marker = directory/'complete.json'
  try:
    cached = json.loads(marker.read_text())
    if cached['fingerprint'] == fingerprint and all(hashlib.sha256((directory/name).read_bytes()).hexdigest() == cached['artifact_hashes'][name]
                                                    for name in ('kernel.pdi','insts.bin')):
      return cached
  except (FileNotFoundError,KeyError,json.JSONDecodeError): pass
  marker.unlink(missing_ok=True)
  with (directory/'build.log').open('w') as log:
    for command in commands:
      log.write(json.dumps(command)+'\n')
      log.flush()
      subprocess.run(command,cwd=directory,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
      if command is commands[0]:
        frames = [line.split('\t') for line in (directory/'kernel.su').read_text().splitlines()]
        if any(frame[-1] != 'static' for frame in frames) or sum(int(frame[-2]) for frame in frames) > 7168:
          raise RuntimeError(f'{mode}: kernel exceeds the existing stack bound; see {directory}')
        manifest['stack_bytes'] = sum(int(frame[-2]) for frame in frames)
  pdi,inst = (directory/'kernel.pdi').read_bytes(),(directory/'insts.bin').read_bytes()
  if not pdi or not inst or len(inst)%4: raise RuntimeError(f'invalid compiled artifact in {directory}')
  manifest.update(pdi_bytes=len(pdi),instruction_bytes=len(inst),
                  artifact_hashes={name:hashlib.sha256(data).hexdigest() for name,data in (('kernel.pdi',pdi),('insts.bin',inst))})
  marker.write_text(json.dumps(manifest,indent=2)+'\n')
  return manifest

def compare_results(scalar,vector):
  import numpy as np
  finite = np.isfinite(scalar)&np.isfinite(vector)
  def ordered_bits(value):
    bits = value.view(np.uint32).astype(np.int64)
    return np.where(bits&0x80000000,0x80000000-(bits&0x7fffffff),0x80000000+bits)
  return {'max_abs':float(np.max(np.abs(scalar.astype(np.float64)-vector.astype(np.float64)))),
          'max_ulp_finite':int(np.max(np.abs(ordered_bits(scalar[finite])-ordered_bits(vector[finite])))) if finite.any() else None,
          'different_elements':int(np.count_nonzero(scalar.view(np.uint32)!=vector.view(np.uint32)))}

def benchmark(cases:list[str],artifacts:dict,root:pathlib.Path,warmups:int,repeats:int) -> list[dict]:
  import numpy as np
  from tinygrad.runtime.ops_xdna import XDNAProgram
  from tinygrad.runtime.support.xdna import XDNA
  results = []
  with XDNA(context_cache=2) as raw:
    dev = SimpleNamespace(raw=raw,packet_in=raw.alloc(MAX_PACKET_BYTES),packet_out=raw.alloc(MAX_PACKET_BYTES),
                          batch_in=raw.alloc(MAX_PACKET_BYTES*MAX_GEMM_BATCH),batch_out=raw.alloc(MAX_PACKET_BYTES*MAX_GEMM_BATCH))
    for index,name in enumerate(cases):
      m,k,n = CASES[name]
      meta = metadata(m,k,n)
      program = SimpleNamespace(meta=meta,dev=dev)
      rng = np.random.default_rng(212+index)
      a = rng.standard_normal((m,k),dtype=np.float32)
      b = rng.standard_normal((k,n),dtype=np.float32)
      reference = a@b
      output = np.empty((m,n),dtype=np.float32)
      payloads = {mode:tuple((pathlib.Path(artifacts[name][mode]['directory'])/file).read_bytes()
                            for file in ('kernel.pdi','insts.bin')) for mode in ('scalar','vector')}
      samples = {mode:[] for mode in payloads}
      outputs = {}
      def run(mode:str):
        output.fill(np.nan)
        with raw.lock:
          start = time.perf_counter()
          raw.load(*payloads[mode])
          loaded = time.perf_counter()
          dispatch = XDNAProgram._gemm(program,(a.ctypes.data,b.ctypes.data,output.ctypes.data),True,10000)
          done = time.perf_counter()
        np.testing.assert_allclose(output,reference,rtol=3e-4,atol=2e-4,equal_nan=False,
                                   err_msg=f'{name} {mode} failed existing float32 tolerance')
        outputs[mode] = output.copy()
        return {'wall_s':done-start,'gemm_s':done-loaded,'load_s':loaded-start,'dispatch_s':dispatch}
      print(json.dumps({'case':name,'mkn':[m,k,n],'packets':gemm_packet_count(meta['gemm']),
                        'submissions':(gemm_packet_count(meta['gemm'])+MAX_GEMM_BATCH-1)//MAX_GEMM_BATCH,
                        'warmups':warmups,'repeats':repeats}),flush=True)
      for _ in range(warmups):
        for mode in ('scalar','vector'): run(mode)
      for iteration in range(repeats):
        for mode in (('scalar','vector') if iteration%2 == 0 else ('vector','scalar')):
          samples[mode].append(run(mode))
      medians = {mode:{field:statistics.median(sample[field] for sample in values) for field in values[0]}
                 for mode,values in samples.items()}
      cpu_errors = {mode:compare_results(reference,actual) for mode,actual in outputs.items()}
      vector_error = compare_results(outputs['scalar'],outputs['vector'])
      # Change both inputs after measurement, reusing their addresses and the
      # cached contexts. A stale successful output must fail this separate check.
      a[:] = rng.standard_normal(a.shape,dtype=np.float32)
      b[:] = rng.standard_normal(b.shape,dtype=np.float32)
      reference = a@b
      for mode in ('vector','scalar'): run(mode)
      result = {'case':name,'mkn':[m,k,n],'medians':medians,'samples':samples,
                'vector_vs_scalar':vector_error,'vs_cpu':cpu_errors,
                'fresh_input_vs_cpu':{mode:compare_results(reference,actual) for mode,actual in outputs.items()},
                'numpy_tolerance':{'rtol':3e-4,'atol':2e-4},'context_capacity':2}
      results.append(result)
      (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')
      print(json.dumps(result),flush=True)
  return results

def main():
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run',action='store_true',help='explicitly run the experiment on the NPU after building')
  parser.add_argument('--case',action='append',choices=CASES)
  parser.add_argument('--artifacts',type=pathlib.Path,default=pathlib.Path('/tmp/xdna_vector_bench_artifacts'))
  parser.add_argument('--warmups',type=int,default=3)
  parser.add_argument('--repeats',type=int,default=5)
  args = parser.parse_args()
  if args.warmups < 0 or args.repeats < 1: parser.error('warmups must be >=0 and repeats >=1')
  peano,aiecc = os.environ.get('XDNA_PEANO'),os.environ.get('XDNA_AIECC')
  if not peano or not aiecc: parser.error('enter the repository Nix development shell')
  cases = list(dict.fromkeys(args.case or CASES))
  root = args.artifacts.resolve()
  root.mkdir(parents=True,exist_ok=True)
  artifacts = {}
  for name in cases:
    meta = metadata(*CASES[name])
    artifacts[name] = {mode:build(meta,mode,root,peano,aiecc) for mode in ('scalar','vector')}
    print(json.dumps({'built_case':name,'artifacts':{mode:{key:data[key] for key in ('directory','stack_bytes','pdi_bytes')}
                                                    for mode,data in artifacts[name].items()}}),flush=True)
  (root/'cases.json').write_text(json.dumps(artifacts,indent=2)+'\n')
  if args.run: benchmark(cases,artifacts,root,args.warmups,args.repeats)
  else: print('Build only; NPU was not opened. Add --run to compare kernels on hardware.')

if __name__ == '__main__': main()
