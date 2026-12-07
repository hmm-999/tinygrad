#!/usr/bin/env python3
"""Native XDNA BF16 products and separate FP32 accumulation. Builds only unless --run.

From the repository Nix shell:
  python extra/xdna/bf16_probe.py
  python extra/xdna/bf16_probe.py --run --reuse --report /tmp/xdna_bf16_report.json
  python extra/xdna/bf16_probe.py --run --reuse --guard-sweep --modes default

Inputs are actual 16-bit BF16 storage. No FP32 input is silently narrowed. Each
lane performs either one product or four products added in the original K order.
Compare native arithmetic to scalar FP32 multiplication plus the hardware FP32
adder, and independently compare that baseline to host FP32. A second scalar
baseline flushes BF16 input subnormals, matching current unsupported-dtype
decomposition. Neither baseline silently flushes FP32 products.

Guard-admitted comparisons are reported separately for absolute BF16 words in
0x2000..0x5f7f. Products use the first pair; ordered reductions require all K
pairs to pass. Initial FP32 accumulators are unrestricted, including specials.
Exit 2 reports out-of-guard native/scalar differences; exit 3 reports differences
inside the guard. NaN payload differences remain separate from semantics.
This is a diagnostic, not an assertion that BF16 hardware implements all IEEE
special values or gradual underflow. Source, assembly, commands, tool paths and
SHA256 hashes are retained. --reuse verifies every saved artifact hash.

Native BF16 versus emulated FP32: https://xilinx.github.io/aie_api/group__group__arithmetic.html
"""
from __future__ import annotations
import argparse, collections, hashlib, itertools, json, os, pathlib, random, struct, subprocess, sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from extra.xdna.fp32_probe import Comparison, FLAGS, MODES, host_refs, to_bits
from tinygrad.renderer.xdna import tile_program

N, MAX_K = 32, 4
NAMES = ('scalar_mul','native_mul','scalar_madd','native_madd','reload_madd','vector_add_scalar_product',
         'scalar_reduce','native_reduce','scalar_ftz_mul','scalar_ftz_madd','scalar_ftz_reduce','echo_a','echo_b','echo_c')
SIZE = 64+len(NAMES)*N*4
ARTIFACTS = ('kernel.cpp','design.mlir','kernel.o','kernel.s','kernel.pdi','insts.bin')
Case = tuple[str,tuple[int,...],tuple[int,...],int]

def widen(bits:int,flush:bool=False) -> int: return (bits & 0x8000 if flush and not bits & 0x7f80 else bits)<<16
def bf16_bits(value:float) -> int:
  bits = to_bits(value)
  if bits & 0x7fffffff > 0x7f800000: return (bits>>16)|0x40
  return (bits+0x7fff+((bits>>16)&1))>>16

def host_reduce(a:tuple[int,...],b:tuple[int,...],c:int,flush:bool=False) -> int:
  for x,y in zip(a,b): c = host_refs(widen(x,flush),widen(y,flush),c)[2]
  return c

def guarded(a:tuple[int,...],b:tuple[int,...]) -> bool:
  return all(0x2000 <= (word&0x7fff) <= 0x5f7f for values in (a,b) for word in values)

def cases(random_count:int,exhaustive:bool=False,guard_sweep:bool=False) -> list[Case]:
  data:list[Case] = []
  def put(label,a,b,c=0): data.append((label,tuple(a) if isinstance(a,tuple) else (a,),tuple(b) if isinstance(b,tuple) else (b,),c))
  edges = [0,1,2,0x3f,0x40,0x7e,0x7f,0x80,0x81,0xff,0x100,0x3d80,0x3f00,0x3f7f,
           0x3f80,0x3f81,0x3fff,0x4000,0x7f00,0x7f7e,0x7f7f,0x7f80,0x7f81,0x7fc0,0x7fff]
  edges = list(dict.fromkeys(edges+[x^0x8000 for x in edges]))
  for a,b in itertools.product(edges,repeat=2): put('edge_cross',a,b)
  for exponent,mantissa in itertools.product((1,2,16,32,63,100,126,127,128,150,190,230,253,254),(0,1,63,64,126,127)):
    a = (exponent<<7)|mantissa
    for b in (0x3f00,0x3f7f,0x3f80,0x3f81,0x3fff,0x4000):
      put('normal_exponent',a,b)
      product = host_refs(widen(a),widen(b),0)[0]
      if product & 0x7fffffff < 0x7f800000: put('product_cancel',a,b,product^0x80000000)
    put('ordered_cancel',(a,0x3f80,a^0x8000,0x3f80),(0x3f80,)*4)
  for a,b in itertools.product((0,0x8000,1,0x8001,0x80,0x8080,0x3f80,0xbf80,0x7f7f,0xff7f,0x7f80,0x7fc1),repeat=2):
    put('reduce_special',(a,b,a^0x8000,b^0x8000),(0x3f80,)*4)
  # Reduction order and product underflow are deliberately visible in these cases.
  put('order_sensitive',(0x4b80,0x3f80,0xcb80,0x3f80),(0x3f80,)*4)
  put('product_subnormal',0x80,0x3f00)
  put('subnormal_becomes_normal',1,0x7f00)
  put('negative_zero',0x8000,0x3f80,0x80000000)
  # Include each side of both guard boundaries, representative mantissas, and
  # all sign combinations. These are actual BF16 words, not float conversions.
  for exponent,mantissa in itertools.product((63,64,65,126,127,128,189,190,191),(0,1,63,64,126,127)):
    for a_sign,b_sign,b_word in itertools.product((0,0x8000),(0,0x8000),
                                                  (0x1fff,0x2000,0x2001,0x3f7f,0x3f80,0x3f81,0x5f7e,0x5f7f,0x5f80)):
      a,b = ((exponent<<7)|mantissa)^a_sign,b_word^b_sign
      put('guard_boundary',a,b)
      if guarded((a,),(b,)):
        put('guard_product_cancel',a,b,host_refs(widen(a),widen(b),0)[0]^0x80000000)
  initial = (0,0x80000000,1,0x80000001,0x7fffff,0x800000,0x3f800000,0xbf800000,
             0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00001,0xffc12345)
  for (a_word,b_word),a_sign,b_sign,c in itertools.product(
      ((0x2000,0x2000),(0x2000,0x5f7f),(0x207f,0x207f),(0x3f7f,0x3f81),(0x5f7e,0x5f7f),(0x5f7f,0x5f7f)),
      (0,0x8000),(0,0x8000),initial):
    a,b = a_word^a_sign,b_word^b_sign
    put('guard_initial_special',a,b,c)
    put('guard_ordered_cancel',(a,a,a^0x8000,a^0x8000),(b,)*4,c)
    put('guard_order_sensitive',(a,0x3f80,a^0x8000,0x3f80),(b,)*4,c)
  rng = random.Random(20261207)
  for _ in range(random_count):
    a,b,c = rng.getrandbits(16),rng.getrandbits(16),rng.getrandbits(32)
    put('random_bits',a,b,c)
    a,b = (bf16_bits(rng.uniform(-8,8)) for _ in range(2))
    put('model_range',a,b,to_bits(rng.uniform(-8,8)))
    a,b = (tuple(bf16_bits(rng.uniform(-8,8)) for _ in range(MAX_K)) for _ in range(2))
    put('model_reduce',a,b,to_bits(rng.uniform(-8,8)))
  if exhaustive:
    for a in range(65536): put('exhaustive_times_one',a,0x3f80)
  if guard_sweep:
    # 262144 additional cases: every A bit pattern against range endpoints and
    # two adjacent near-one B values. Both A signs and all special encodings occur.
    for a,b in itertools.product(range(65536),(0x2000,0x3f80,0x3f81,0x5f7f)): put('guard_sweep',a,b)
  return data

def packets(data:list[Case]):
  # Each packet uses a common K, with zero padding only in unused lanes.
  for k in sorted({len(row[1]) for row in data}):
    rows = [row for row in data if len(row[1]) == k]
    for start in range(0,len(rows),N): yield rows[start:start+N]

def pack(chunk:list[Case],mode:int,seq:int) -> bytes:
  if not chunk or len(chunk)>N: raise ValueError('packet requires 1..32 cases')
  k = len(chunk[0][1])
  if not 1 <= k <= MAX_K or any(len(a)!=k or len(b)!=k for _,a,b,_ in chunk): raise ValueError('inconsistent packet reduction lengths')
  packet = bytearray(SIZE)
  struct.pack_into('<III',packet,0,mode,seq,k)
  for lane,(_,a,b,c) in enumerate(chunk):
    for depth,(x,y) in enumerate(zip(a,b)):
      struct.pack_into('<H',packet,64+2*(depth*N+lane),x)
      struct.pack_into('<H',packet,64+2*MAX_K*N+2*(depth*N+lane),y)
    struct.pack_into('<I',packet,64+4*MAX_K*N+4*lane,c)
  return bytes(packet)

def digest(data:bytes) -> str: return hashlib.sha256(data).hexdigest()
def write_json(path:pathlib.Path,data):
  path.parent.mkdir(parents=True,exist_ok=True)
  tmp = path.with_name(path.name+'.tmp')
  tmp.write_text(json.dumps(data,indent=2)+'\n')
  tmp.replace(path)

def build(root:pathlib.Path,reuse:bool) -> dict:
  peano,aiecc = os.environ.get('XDNA_PEANO'),os.environ.get('XDNA_AIECC')
  if not peano or not aiecc:
    raise RuntimeError('XDNA compilation needs XDNA_PEANO and XDNA_AIECC; enter the repository Nix dev shell with nix develop')
  source,design = pathlib.Path(__file__).with_suffix('.cpp').read_text(),tile_program(SIZE)
  identity = digest(json.dumps([source,design,FLAGS,peano,aiecc]).encode())
  root.mkdir(parents=True,exist_ok=True)
  marker = root/'manifest.json'
  if reuse:
    try:
      saved = json.loads(marker.read_text())
      if saved['identity'] == identity and all(digest((root/name).read_bytes()) == saved['artifact_hashes'][name] for name in ARTIFACTS):
        return saved
    except (OSError,KeyError,json.JSONDecodeError): pass
  marker.unlink(missing_ok=True)
  (root/'kernel.cpp').write_text(source)
  (root/'design.mlir').write_text(design)
  commands = [[peano+'/bin/clang++',*FLAGS,'-c','kernel.cpp','-o','kernel.o'],
              [peano+'/bin/clang++',*FLAGS,'-S','kernel.cpp','-o','kernel.s'],
              [aiecc,'design.mlir','--peano='+peano,'--get-pdi','--get-npu-insts','--pdi-name=kernel.pdi',
               '--npu-insts-name=insts.bin','--output-dir='+str(root)]]
  for i,command in enumerate(commands):
    print('Build:',pathlib.Path(command[0]).name,flush=True)
    process = subprocess.run(command,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
    (root/f'build_{i}.log').write_text(process.stdout)
    if process.returncode: raise RuntimeError(f'build step {i} failed ({process.returncode}); see {root/f"build_{i}.log"}')
  frames = [line.split('\t') for line in (root/'kernel.su').read_text().splitlines()]
  if any(frame[-1] != 'static' for frame in frames) or sum(int(frame[-2]) for frame in frames)>7168:
    raise RuntimeError('probe exceeds conservative 8 KiB stack budget')
  manifest = {'identity':identity,'peano':peano,'aiecc':aiecc,'flags':FLAGS,'commands':commands,'stack_frames':frames,
              'size':SIZE,'names':NAMES,'artifact_hashes':{name:digest((root/name).read_bytes()) for name in ARTIFACTS}}
  write_json(marker,manifest)
  return manifest

CHECKS = {'native_mul_vs_scalar':('scalar_mul','native_mul'), 'native_madd_vs_scalar':('scalar_madd','native_madd'),
          'native_reduce_vs_scalar':('scalar_reduce','native_reduce'), 'native_mul_vs_ftz':('scalar_ftz_mul','native_mul'),
          'native_madd_vs_ftz':('scalar_ftz_madd','native_madd'), 'native_reduce_vs_ftz':('scalar_ftz_reduce','native_reduce'),
          'vector_add_vs_scalar':('scalar_madd','vector_add_scalar_product'), 'reload_vs_madd':('native_madd','reload_madd')}
GUARD_CHECKS = tuple(name for name in CHECKS if not name.endswith('_vs_ftz'))

def guard_eligible(name:str,a:tuple[int,...],b:tuple[int,...]) -> bool:
  return guarded(a,b) if name=='native_reduce_vs_scalar' else guarded(a[:1],b[:1])

def diagnostic_exit(modes:dict) -> int:
  if any(mode['guard_comparisons'][name]['semantic_mismatches'] for mode in modes.values() for name in GUARD_CHECKS): return 3
  return 2*int(any(mode['comparisons'][name]['semantic_mismatches'] for mode in modes.values() for name in GUARD_CHECKS))

def run(root:pathlib.Path,data:list[Case],modes:list[str],report_path:pathlib.Path) -> int:
  from tinygrad.runtime.support.xdna import XDNA
  manifest = json.loads((root/'manifest.json').read_text())
  payloads = tuple((root/name).read_bytes() for name in ('kernel.pdi','insts.bin'))
  for name,payload in zip(('kernel.pdi','insts.bin'),payloads):
    if digest(payload)!=manifest['artifact_hashes'][name]: raise RuntimeError(f'artifact changed after build: {name}')
  report = {'manifest':manifest,'cases':len(data),'dataset_sha256':digest(json.dumps(data,separators=(',',':')).encode()),
            'probe_sha256':digest(pathlib.Path(__file__).read_bytes()),'guard_abs_bf16_bounds':[0x2000,0x5f7f],
            'categories':dict(collections.Counter(row[0] for row in data)),'modes':{},'status':'running'}
  write_json(report_path,report)
  try:
    with XDNA() as device:
      device.load(*payloads)
      inp,out = device.alloc(SIZE),device.alloc(SIZE)
      for mode in modes:
        comparisons = {name:Comparison() for name in [*CHECKS,'scalar_mul_vs_host','scalar_madd_vs_host','scalar_reduce_vs_host',
                                                     'scalar_ftz_mul_vs_host','scalar_ftz_madd_vs_host','scalar_ftz_reduce_vs_host']}
        guard_comparisons = {name:Comparison() for name in GUARD_CHECKS}
        guard_categories = {name:collections.Counter() for name in GUARD_CHECKS}
        statuses = collections.Counter()
        completed = 0
        def snapshot():
          report['modes'][mode] = {'completed_cases':completed,'comparisons':{name:cmp.report() for name,cmp in comparisons.items()},
                                   'guard_comparisons':{name:cmp.report() for name,cmp in guard_comparisons.items()},
                                   'guard_categories':{name:dict(counts) for name,counts in guard_categories.items()},
                                   'status_counts':dict(statuses)}
          write_json(report_path,report)
        for seq,chunk in enumerate(packets(data)):
          inp.write(pack(chunk,MODES[mode],seq))
          out.write(b'\xa5'*SIZE)
          device.run([inp,out],timeout_ms=10000)
          result = out.read(SIZE)
          status = struct.unpack_from('<16I',result)
          if status[:2] != (0x58424631,seq) or status[8]!=len(chunk[0][1]): raise RuntimeError(f'bad DMA/header {status[:9]}')
          if mode!='default' and status[3]!=MODES[mode]: raise RuntimeError(f'rounding mode not set: {status[3]}')
          statuses[str(status[2:9])] += 1
          arrays = {name:struct.unpack_from('<32I',result,64+128*i) for i,name in enumerate(NAMES)}
          for lane,(label,a,b,c) in enumerate(chunk):
            inputs = tuple(widen(x) for pair in zip(a,b) for x in pair)+(c,)
            if tuple(arrays[name][lane] for name in ('echo_a','echo_b','echo_c')) != (widen(a[0]),widen(b[0]),c):
              raise RuntimeError('input echo mismatch: BF16 storage layout or DMA invalid')
            for name,(ref,got) in CHECKS.items(): comparisons[name].add(label,inputs,arrays[ref][lane],arrays[got][lane])
            for name,cmp in guard_comparisons.items():
              if guard_eligible(name,a,b):
                ref,got = CHECKS[name]
                cmp.add(label,inputs,arrays[ref][lane],arrays[got][lane])
                guard_categories[name][label] += 1
            for flush,suffix in ((False,''),(True,'_ftz')):
              product,_,madd = host_refs(widen(a[0],flush),widen(b[0],flush),c)
              for name,expected in (('mul',product),('madd',madd),('reduce',host_reduce(a,b,c,flush))):
                key = 'scalar'+suffix+'_'+name
                comparisons[key+'_vs_host'].add(label,inputs,expected,arrays[key][lane])
          completed += len(chunk)
          if seq%128 == 0:
            snapshot()
            print(f'{mode}: {completed}/{len(data)} cases',flush=True)
        snapshot()
        print(f'Rounding {mode}, {completed} cases:')
        for name,cmp in comparisons.items():
          print(f'  {name}: mismatch {cmp.semantic_mismatches}, bits {cmp.bit_mismatches}, maxULP {cmp.max_ulp}, zeros {cmp.unexpected_zero}')
        for name,cmp in guard_comparisons.items():
          print(f'  GUARDED {name}: {cmp.count} cases, mismatch {cmp.semantic_mismatches}, bits {cmp.bit_mismatches}')
    report['status'] = 'completed'
    report['diagnostic_exit'] = diagnostic_exit(report['modes'])
    report['guard_passed'] = report['diagnostic_exit'] != 3
  except BaseException as error:
    report.update(status='failed',error_type=type(error).__name__,error=str(error))
    write_json(report_path,report)
    raise
  write_json(report_path,report)
  print('Report:',report_path)
  return report['diagnostic_exit']

def main():
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run',action='store_true',help='explicitly open and execute on the NPU')
  parser.add_argument('--reuse',action='store_true',help='reuse only matching source/tool fingerprint and artifact hashes')
  parser.add_argument('--build-dir',type=pathlib.Path,default=pathlib.Path('/tmp/xdna_bf16_probe_build'))
  parser.add_argument('--report',type=pathlib.Path,default=pathlib.Path('/tmp/xdna_bf16_report.json'))
  parser.add_argument('--modes',nargs='+',choices=MODES,default=['default','even','floor'])
  parser.add_argument('--random-count',type=int,default=1024)
  parser.add_argument('--exhaustive',action='store_true',help='also multiply every BF16 bit pattern by one')
  parser.add_argument('--guard-sweep',action='store_true',help='add 262144 products: every BF16 A against guard endpoints and near-one B')
  args = parser.parse_args()
  if args.random_count<0: parser.error('--random-count must be nonnegative')
  args.build_dir = args.build_dir.resolve()
  try: build(args.build_dir,args.reuse)
  except (RuntimeError,OSError,subprocess.TimeoutExpired) as error: parser.exit(1,f'{parser.prog}: {error}\n')
  data = cases(args.random_count,args.exhaustive,args.guard_sweep)
  print(f'Built {args.build_dir}: {len(data)} cases, {len(NAMES)} outputs, {SIZE} bytes/packet.',flush=True)
  if args.run: return run(args.build_dir,data,args.modes,args.report)
  print('Build only; NPU was not opened. Add --run --reuse for hardware diagnostics.')
  return 0

if __name__ == '__main__': raise SystemExit(main())
