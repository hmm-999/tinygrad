#!/usr/bin/env python3
"""XDNA FP32 numerical probe. Default builds only; --run opens the NPU.

From the tinygrad Nix shell:
  python extra/xdna/fp32_probe.py
  python extra/xdna/fp32_probe.py --run --reuse --report /tmp/xdna_fp32_report.json

Uses only stdlib plus the existing tinygrad compiler layout and raw driver.
Every numerical comparison is diagnostic, with no relaxed pass tolerance.
The "safe" intrinsic emulates FP32 with BF16 products; its name does not promise
IEEE-identical arithmetic. Scalar addition also uses the vector adder, so the
probe checks the scalar baseline against host FP32 arithmetic independently.
Exit 2 means the vector safe arithmetic differs semantically from scalar in at
least one case. NaN payload/sign variations are counted separately from semantics.

Precision background:
https://xilinx.github.io/aie_api/group__group__arithmetic.html
https://docs.amd.com/r/en-US/xapp1406-aie-ml-fp-computation/Sum-of-bfloat16-Representation
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, pathlib, random, struct, subprocess, sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from tinygrad.renderer.xdna import tile_program

N, SIZE = 32, 1600
NAMES = ('scalar_mul','scalar_add','scalar_madd','safe_mul','vector_add','safe_madd','safe_mac',
         'safe_reload_madd','fast_mul','echo_a','echo_b','echo_c')
MODES = {'default':0xffffffff,'even':12,'floor':0}
FLAGS = ['--target=aie2p-none-unknown-elf','-O2','-ffreestanding','-fno-builtin','-fno-math-errno',
         '-fno-unroll-loops','-fwrapv','-ffp-contract=off','-fno-vectorize','-fno-slp-vectorize','-fstack-usage','-Werror']

def from_bits(u): return struct.unpack('<f',struct.pack('<I',u))[0]
def to_bits(x):
  try: return struct.unpack('<I',struct.pack('<f',x))[0]
  except OverflowError: return 0xff800000 if x < 0 else 0x7f800000
def is_nan(u): return (u & 0x7fffffff) > 0x7f800000
def is_finite(u): return (u & 0x7fffffff) < 0x7f800000
def fpclass(u):
  mag = u & 0x7fffffff
  return 'nan' if mag > 0x7f800000 else 'inf' if mag == 0x7f800000 else 'zero' if mag == 0 else 'subnormal' if mag < 0x800000 else 'normal'
def host_refs(a,b,c):
  # Two binary32 inputs have at most 48 product bits: binary64 multiplication
  # followed by packing binary32 gives the correctly rounded binary32 product.
  # Pack after multiplication BEFORE addition to prohibit a fused reference.
  p = to_bits(from_bits(a)*from_bits(b))
  return p,to_bits(from_bits(a)+from_bits(b)),to_bits(from_bits(c)+from_bits(p))
def semantic_equal(a,b): return a == b or (is_nan(a) and is_nan(b))
def ordered(u): return 0x80000000-(u & 0x7fffffff) if u >> 31 else 0x80000000+u

def cases(random_count):
  result = []
  def put(label,a,b,c=0): result.append((label,a,b,c))
  # Ordinary finite products whose nine-term CPU emulation predicts 1 ULP errors:
  # a*b: scalar reference / modeled safe result. These remain hardware hypotheses.
  # 3faf265d*3f3b64f5: 3f803619 / 3f803618
  # 3f9ab686*3fcc5bfa: 3ff70211 / 3ff70212
  for a,b in ((0x3faf265d,0x3f3b64f5),(0x3f9ab686,0x3fcc5bfa)): put('modeled_safe_mismatch',a,b)
  edges = [0,0x80000000,1,2,0x7fff,0x8000,0xffff,0x10000,0x3fffff,0x7fffff,0x800000,0x800001,
         0x0505da61,0x087fffff,0x08800000,0x08800001,0x3f000000,0x3f7fffff,0x3f800000,
         0x3f800001,0x3f807fff,0x3f808000,0x3f808001,0x3fffffff,0x40000000,
         0x7f7effff,0x7f7f0000,0x7f7f7fff,0x7f7f8000,0x7f7fffff,0x7f800000,
         0x7f800001,0x7fc00000,0x7fc12345]
  edges = list(dict.fromkeys(edges+[u ^ 0x80000000 for u in edges]))
  for a in edges:
    for b in edges:
      put('edge_cross',a,b)
  for exponent in (1,2,9,16,17,18,32,63,100,126,127,128,150,190,230,253,254):
    for mantissa in (0,1,2,0x3fff,0x7fff,0x8000,0x8001,0xffff,0x10000,0x3fffff,0x7ffffd,0x7fffff):
      a = (exponent << 23)|mantissa
      for delta in (-2,-1,0,1,2):
        if 0 < a+delta < 0x7f800000:
          put('adjacent_cancel_add',a,(a+delta)^0x80000000)
          put('adjacent_cancel_madd',a,0x3f800000,(a+delta)^0x80000000)
      for b in (0x3f800001,0x3f7fffff,0x3f808000,0xbf800001):
        p = host_refs(a,b,0)[0]
        if is_finite(p): put('product_cancel',a,b,p^0x80000000)
  # Classical contraction-sensitive case: rounded product is 1, true product
  # differs, so a fused result would not match the required separate arithmetic.
  put('contraction',0x3f800001,0x3f7ffffe,0xbf800000)
  rng = random.Random(20261207)
  for _ in range(random_count):
    a,b,c = (rng.getrandbits(32) for _ in range(3))
    put('random_bits',a,b,c)
    a,b,c = (to_bits(rng.uniform(-8,8)) for _ in range(3))
    put('random_model_range',a,b,c)
    put('random_product_cancel',a,b,host_refs(a,b,0)[0]^0x80000000)
  return result

def build(root,reuse):
  peano,aiecc = os.environ.get('XDNA_PEANO'),os.environ.get('XDNA_AIECC')
  if not peano or not aiecc:
    raise RuntimeError('XDNA compilation needs XDNA_PEANO and XDNA_AIECC; enter the repository Nix dev shell with nix develop')
  source = pathlib.Path(__file__).with_suffix('.cpp').read_text()
  design = tile_program(SIZE)
  identity = hashlib.sha256((source+design+json.dumps(FLAGS)+peano+aiecc).encode()).hexdigest()
  root.mkdir(parents=True,exist_ok=True)
  if reuse and all((root/n).exists() for n in ('kernel.pdi','insts.bin','manifest.json')):
    if json.loads((root/'manifest.json').read_text())['identity'] == identity: return
  (root/'kernel.cpp').write_text(source)
  (root/'design.mlir').write_text(design)
  cmds = [[peano+'/bin/clang++',*FLAGS,'-c','kernel.cpp','-o','kernel.o'],
        [peano+'/bin/clang++',*FLAGS,'-S','kernel.cpp','-o','kernel.s'],
        [aiecc,'design.mlir','--peano='+peano,'--get-pdi','--get-npu-insts','--pdi-name=kernel.pdi',
         '--npu-insts-name=insts.bin','--output-dir='+str(root)]]
  for i,cmd in enumerate(cmds):
    print('Build:',pathlib.Path(cmd[0]).name,flush=True)
    process = subprocess.run(cmd,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
    (root/f'build_{i}.log').write_text(process.stdout)
    if process.returncode:
      print(process.stdout,file=sys.stderr)
      raise RuntimeError(f'build step {i} failed ({process.returncode})')
  frames = [line.split('\t') for line in (root/'kernel.su').read_text().splitlines()]
  if any(f[-1] != 'static' for f in frames) or sum(int(f[-2]) for f in frames) > 7168:
    raise RuntimeError('probe exceeds conservative 8 KiB stack budget')
  (root/'manifest.json').write_text(json.dumps({'identity':identity,'peano':peano,'aiecc':aiecc,'flags':FLAGS,
    'stack_frames':frames,'size':SIZE,'names':NAMES},indent=2))

class Comparison:
  def __init__(self):
    self.count = 0
    self.bit_mismatches = 0
    self.semantic_mismatches = 0
    self.signed_zero_mismatches = 0
    self.unexpected_zero = 0
    self.unexpected_nonfinite = 0
    self.max_ulp = 0
    self.max_abs = 0.0
    self.by_category = collections.Counter()
    self.examples = []
  def add(self,label,inputs,ref,got):
    self.count += 1
    if ref == got: return
    self.bit_mismatches += 1
    if semantic_equal(ref,got): return
    self.semantic_mismatches += 1
    self.by_category[label] += 1
    self.signed_zero_mismatches += int((ref & 0x7fffffff) == (got & 0x7fffffff) == 0)
    self.unexpected_zero += int((got & 0x7fffffff) == 0 and is_finite(ref) and (ref & 0x7fffffff) != 0)
    self.unexpected_nonfinite += int(is_finite(ref) and not is_finite(got))
    if is_finite(ref) and is_finite(got):
      self.max_ulp = max(self.max_ulp,abs(ordered(ref)-ordered(got)))
      self.max_abs = max(self.max_abs,abs(from_bits(ref)-from_bits(got)))
    if len(self.examples) < 12:
      self.examples.append({'category':label,'inputs_hex':[f'{x:08x}' for x in inputs],
        'reference_hex':f'{ref:08x}','actual_hex':f'{got:08x}','reference_class':fpclass(ref),'actual_class':fpclass(got)})
  def report(self): return {**self.__dict__,'by_category':dict(self.by_category)}

def run(root,data,modes,report_path):
  from tinygrad.runtime.support.xdna import XDNA
  reports = {}
  checks = {'safe_mul_vs_scalar':('scalar_mul','safe_mul'),'vector_add_vs_scalar':('scalar_add','vector_add'),
    'safe_madd_vs_scalar':('scalar_madd','safe_madd'),'safe_mac_vs_scalar':('scalar_madd','safe_mac'),
    'safe_reload_madd_vs_scalar':('scalar_madd','safe_reload_madd'),'fast_mul_vs_scalar':('scalar_mul','fast_mul'),
    'safe_mac_vs_madd':('safe_madd','safe_mac'),'safe_reload_vs_madd':('safe_madd','safe_reload_madd')}
  with XDNA() as device:
    device.load((root/'kernel.pdi').read_bytes(),(root/'insts.bin').read_bytes())
    inp,out = device.alloc(SIZE),device.alloc(SIZE)
    for mode in modes:
      comparisons = {name:Comparison() for name in [*checks,'scalar_mul_vs_host','scalar_add_vs_host','scalar_madd_vs_host']}
      statuses = collections.Counter()
      for seq,start in enumerate(range(0,len(data),N)):
        chunk = data[start:start+N]
        padded = chunk+[('pad',0,0,0)]*(N-len(chunk))
        packet = bytearray(SIZE)
        struct.pack_into('<II',packet,0,MODES[mode],seq)
        for j in range(3): struct.pack_into('<32I',packet,64+128*j,*(row[j+1] for row in padded))
        inp.write(packet)
        out.write(b'\xa5'*SIZE)
        device.run([inp,out],timeout_ms=10000)
        result = out.read(SIZE)
        status = struct.unpack_from('<16I',result)
        if status[:2] != (0x58465031,seq): raise RuntimeError(f'bad DMA/header {status[:2]}')
        if mode != 'default' and status[3] != MODES[mode]: raise RuntimeError(f'rounding mode not set: {status[3]}')
        statuses[str(status[2:8])] += 1
        arrays = {name:struct.unpack_from('<32I',result,64+128*i) for i,name in enumerate(NAMES)}
        for i,(label,a,b,c) in enumerate(chunk):
          inputs = (a,b,c)
          if tuple(arrays[name][i] for name in ('echo_a','echo_b','echo_c')) != inputs:
            raise RuntimeError('input vector echo mismatch: layout or DMA invalid')
          for name,(ref,got) in checks.items(): comparisons[name].add(label,inputs,arrays[ref][i],arrays[got][i])
          for name,ref in zip(('scalar_mul','scalar_add','scalar_madd'),host_refs(a,b,c)):
            comparisons[name+'_vs_host'].add(label,inputs,ref,arrays[name][i])
        if seq and seq%128 == 0: print(f'{mode}: {min(start+N,len(data))}/{len(data)} cases',flush=True)
      reports[mode] = {'comparisons':{name:val.report() for name,val in comparisons.items()},'status_counts':dict(statuses)}
      print(f'Rounding {mode}, {len(data)} cases:')
      for name,c in comparisons.items():
        print(f'  {name}: mismatch {c.semantic_mismatches}, bits {c.bit_mismatches}, maxULP {c.max_ulp}, zeros {c.unexpected_zero}')
      # Persist complete results after each mode, even if a later mode fails.
      report_path.write_text(json.dumps({'manifest':json.loads((root/'manifest.json').read_text()),
        'cases':len(data),'categories':dict(collections.Counter(x[0] for x in data)),'modes':reports},indent=2))
  print('Report:',report_path)
  return int(any(mode['comparisons'][name]['semantic_mismatches'] for mode in reports.values()
                 for name in ('safe_mul_vs_scalar','vector_add_vs_scalar','safe_madd_vs_scalar',
                              'safe_mac_vs_scalar','safe_reload_madd_vs_scalar')))*2

def main():
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run',action='store_true',help='explicitly open and execute on the NPU')
  parser.add_argument('--reuse',action='store_true',help='reuse compiled files only when fingerprint matches')
  parser.add_argument('--build-dir',type=pathlib.Path,default=pathlib.Path('/tmp/xdna_fp32_probe_build'),
                      help = 'build artifacts (default: /tmp/xdna_fp32_probe_build)')
  parser.add_argument('--report',type=pathlib.Path,default=pathlib.Path('/tmp/xdna_fp32_report.json'),
                      help = 'hardware diagnostic JSON (default: /tmp/xdna_fp32_report.json)')
  parser.add_argument('--modes',nargs='+',choices=MODES,default=['default','even','floor'])
  parser.add_argument('--random-count',type=int,default=1024)
  args = parser.parse_args()
  if args.random_count < 0: parser.error('--random-count must be nonnegative')
  args.build_dir = args.build_dir.resolve()
  try: build(args.build_dir,args.reuse)
  except (RuntimeError,OSError,subprocess.TimeoutExpired) as error: parser.exit(1,f'{parser.prog}: {error}\n')
  data = cases(args.random_count)
  print(f'Built {args.build_dir}: {len(data)} cases, {len(NAMES)} outputs, {SIZE} bytes/packet.',flush=True)
  if not args.run:
    print('Build only; NPU was not opened. Add --run --reuse for hardware diagnostics.')
    return 0
  return run(args.build_dir,data,args.modes,args.report)

if __name__ == '__main__': raise SystemExit(main())
