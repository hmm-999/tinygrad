"""Run a Qwen3.5-2B decode projection from the installed FLM weight bytes on XDNA.

In the Nix shell, run python -m extra.xdna.q4k_projection_bench --output /tmp/xdna-q4k.json
The MLP projections use a seeded activation. --projection qkv uses the first block's normalized chat-start token embedding.
Only the CPU reference expands the projection weights. Set --cores 1 or --cores 4 to compare the same math on the same operands.
"""
import argparse, hashlib, json, pathlib, statistics, time
from unittest.mock import patch
import numpy as np
from extra.xdna.q4k_weights import (QWEN35_DOWN_NAME, QWEN35_GATE_NAME, QWEN35_QKV_NAME, QWEN35_UP_NAME, decode_q4k,
                                    load_qwen35_down, load_qwen35_gate, load_qwen35_qkv_input, load_qwen35_up)
from tinygrad import Device, Tensor, TinyJit
from tinygrad.renderer.xdna_q4k import q4k_gemv
from tinygrad.renderer.xdna_q4k_design import q4k_core_count

def main():
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--model',type=pathlib.Path,default=pathlib.Path.home()/'.config/flm/models/Qwen3.5-2B-NPU2/model.q4nx')
  parser.add_argument('--rows',type=int,help='number of consecutive output rows from the start of the layer; defaults to all')
  parser.add_argument('--projection',choices=('up','qkv','gate','down'),default='up')
  parser.add_argument('--implementation',choices=('scalar','vector'),default='vector')
  parser.add_argument('--cores',choices=(1,4),type=int,help='override automatic selection of compute tiles')
  parser.add_argument('--repeats',type=int,default=5)
  parser.add_argument('--output',type=pathlib.Path)
  args = parser.parse_args()
  if args.repeats < 1: parser.error('repeats must be positive')
  if args.output is not None and args.output.resolve()==args.model.resolve(): parser.error('report and checkpoint paths must differ')
  if args.projection=='qkv':
    tiles,sample = load_qwen35_qkv_input(args.model,248045)
    name,description = QWEN35_QKV_NAME,'token 248045 (<|im_start|>), CPU reconstructed input RMSNorm, BF16 widened to FP32'
  else:
    name,loader = {'up':(QWEN35_UP_NAME,load_qwen35_up),'gate':(QWEN35_GATE_NAME,load_qwen35_gate),
                   'down':(QWEN35_DOWN_NAME,load_qwen35_down)}[args.projection]
    tiles = loader(args.model)
    sample = np.random.default_rng(42).standard_normal(tiles.shape[1]*256,dtype=np.float32)
    description = 'seeded FP32, seed 42'
  rows = tiles.shape[0]*32 if args.rows is None else args.rows
  if rows > tiles.shape[0]*32: parser.error('rows exceeds the output dimension of the selected projection')
  try: cores = q4k_core_count(rows,len(sample),args.cores)
  except ValueError as e: parser.error(str(e))
  tiles = tiles[:rows//32]
  dense = decode_q4k(tiles).astype(np.float64)
  x = Tensor.empty(len(sample),device='XDNA').realize()
  w = Tensor(tiles.copy(),device='XDNA').realize()
  def set_input(a): x._buffer().host[:] = memoryview(a).cast('B')
  @TinyJit
  def project(a,b): return q4k_gemv(a,b,cores=cores,implementation=args.implementation).realize()
  errors = {}
  def check(name,y,ref):
    np.testing.assert_allclose(y,ref,rtol=2e-4,atol=2e-4,equal_nan=False)
    errors[name] = float(np.max(np.abs(y-ref)))
  set_input(sample)
  reference = dense @ sample.astype(np.float64)
  for i in range(3): check(f'warmup_{i}',project(x,w).numpy(),reference)
  raw = Device['XDNA'].raw
  with patch.object(raw,'run',wraps=raw.run) as dispatch:
    result = project(x,w)
    check('audited',result.numpy(),reference)
  dispatch.assert_called_once()
  bound = [t._buffer()._buf for t in (x,w,result)]
  if dispatch.call_args.args[0]!=[a.bo for a in bound] or dispatch.call_args.kwargs['views']!=[(a.offset,a.nbytes) for a in bound]:
    raise AssertionError('projection did not bind the three tensor buffer views directly')
  times = []
  for i in range(args.repeats):
    start = time.perf_counter()
    actual = project(x,w).numpy()
    times.append(time.perf_counter()-start)
    check(f'replay_{i}',actual,reference)
  output_sha256 = hashlib.sha256(actual).hexdigest()
  # Activate exactly one feature. The result must be the corresponding column, across every packed row group.
  impulse = np.zeros_like(sample)
  impulse[257] = 1
  set_input(impulse)
  check('impulse',project(x,w).numpy(),dense[:,257])
  # Change a weight at the same BO address in a private tensor, leaving the checkpoint untouched.
  changed = tiles.copy()
  changed[0,1,512+16] ^= 0xff  # both nibbles for rows 0/1 at feature 257
  new_column = dense[:,257].copy()
  new_column[:32] = decode_q4k(changed[:1,1:2])[:,1]
  if np.array_equal(new_column,dense[:,257]): raise AssertionError('chosen edit did not change the reference output')
  w._buffer().host[:] = memoryview(changed).cast('B')
  check('changed_weights',project(x,w).numpy(),new_column)
  report = {'tensor':name,'shape_nk':[rows,len(sample)],'cores':cores,'implementation':args.implementation,
            'input':description,'input_sha256':hashlib.sha256(sample).hexdigest(),
            'weight_layout':'FLM Q4_K','packed_bytes':tiles.nbytes,'packed_sha256':hashlib.sha256(memoryview(tiles).cast('B')).hexdigest(),
            'output_sha256':output_sha256,
            'warmup_calls':3,'submissions_per_replay':dispatch.call_count,'reference':'FLOAT64 dot of decoded checkpoint values',
            'rtol':2e-4,'atol':2e-4,'max_abs_errors':errors,'timing':'warm synchronous TinyJit replay including FP32 readback',
            'wall_s':times,'median_s':statistics.median(times)}
  if args.output: args.output.write_text(json.dumps(report,indent=2)+'\n')
  print(json.dumps(report,indent=2))

if __name__=='__main__': main()
