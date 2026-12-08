"""Verify Qwen3.5-2B decoder prefixes ending at a full-attention block on consecutive chat tokens."""
import argparse, hashlib, json, pathlib, statistics, time
import numpy as np
from tinygrad import Tensor, TinyJit, UOp
from extra.xdna.q4k_weights import QWEN35_FILE_SHA256
from extra.xdna.qwen35_block import block_step, build_qwen35_block
from extra.xdna.qwen35_block_bench import ATOL, RTOL, TOKEN_IDS, audit, check_step, compare
from extra.xdna.qwen35_block_reference import block_reference_step, dense_block_weights, full_attention_reference_step
from extra.xdna.qwen35_block_weights import load_qwen35_prefix

def references(weights, embeddings):
  # Decode one layer at a time. Each token consumes its own previous layer's FP64 output.
  inputs, layers = embeddings, []
  for index,layer in enumerate(weights):
    dense = dense_block_weights(layer)
    if 'qkv' in layer:
      first = block_reference_step(dense,inputs[0],np.zeros((3,6144)),np.zeros((16,128,128)))
      second = block_reference_step(dense,inputs[1],first['conv_state'],first['recurrent_state'])
    else:
      first = full_attention_reference_step(dense,inputs[0],np.empty((2,2,0,256),dtype=np.float16))
      second = full_attention_reference_step(dense,inputs[1],first['kv_cache'])
      if index==len(weights)-1: no_history = full_attention_reference_step(dense,inputs[1],np.zeros_like(first['kv_cache']))
    layers.append((first,second))
    inputs = first['output'],second['output']
    del dense
  return layers,no_history

def check_attention(block, actual, reference):
  return {'output':compare(actual,reference['output']),**check_cache(block,reference['kv_cache'])}

def check_cache(block, expected):
  cache = block.cache_kv.numpy()[:,0,:,:expected.shape[2]]
  assert cache.shape==expected.shape and cache.dtype==np.float16 and np.isfinite(cache).all() and np.isfinite(expected).all()
  # Allow the adjacent FP16 value when FP32 projection errors cross a rounding midpoint.
  neighbor = np.nextafter(expected.astype(np.float16),cache)
  distance = np.minimum(abs(cache.astype(np.float64)-expected),abs(cache.astype(np.float64)-neighbor))
  assert np.all(distance<=ATOL+RTOL*abs(expected)), f'FP16 cache error beyond one neighbor: {distance.max()}'
  return {'kv_cache':float(np.max(abs(cache.astype(np.float64)-expected)))}

def run(path, device, repeats, context, depth):
  weights,embeddings = load_qwen35_prefix(path,TOKEN_IDS,depth)
  expected,without_kv = references(weights,embeddings)
  blocks = [build_qwen35_block(w,device=device,max_context=context) for w in weights]
  del weights
  tokens = [Tensor(e.copy(),device=device).realize() for e in embeddings]
  def check(i,actual,ref): return (check_attention if 'kv_cache' in ref else check_step)(blocks[i],actual,ref)
  errors, before_attention = [], None
  for pos,x in enumerate(tokens):
    errors.append([])
    for i,block in enumerate(blocks):
      if i==depth-1 and pos==1: before_attention = x
      x = block_step(block,x,pos).realize()
      try: errors[pos].append(check(i,x.numpy(),expected[i][pos]))
      except AssertionError as e: raise AssertionError(f'block {i} token {pos} on {device}: {e}') from e
  second_output = x.numpy().copy()
  full = blocks[-1]
  full.cache_kv[:,:,:,0:1].assign(0).realize()
  isolated = block_step(full,before_attention,1).numpy()
  cleared = check_attention(full,isolated,without_kv)
  effect = float(np.max(abs(isolated-second_output)))
  if np.allclose(isolated,second_output,rtol=RTOL,atol=ATOL): raise AssertionError('last full-attention block ignored the first cached token')

  position = UOp.variable('position',0,context-1)
  @TinyJit
  def decode(x,pos):
    for block in blocks: x = block_step(block,x,pos)
    return x.realize()
  def replay(): return [decode(x,position.bind(pos)).numpy() for pos,x in enumerate(tokens)]
  def verify(outputs):
    for pos,out in enumerate(outputs): compare(out,expected[-1][pos]['output'],f'warm block {depth-1} token {pos}')
  for _ in range(3): verify(replay())
  groups = depth//4
  counts = audit(replay,packed_projections=50*groups,recurrent_updates=6*groups) if device=='XDNA' else {}
  times = []
  for _ in range(repeats):
    start = time.perf_counter()
    outputs = replay()
    times.append(time.perf_counter()-start)
    verify(outputs)
  # The outer JIT can prune unused side effects. Compare all its persistent states after replay.
  warm_states = []
  for i,block in enumerate(blocks):
    ref = expected[i][1]
    if 'kv_cache' in ref: warm_states.append(check_cache(block,ref['kv_cache']))
    else: warm_states.append({k:compare(getattr(block,k).numpy()[0],ref[k],k) for k in ('conv_state','recurrent_state')})
  return {'model':f'Qwen3.5-2B blocks 0-{depth-1}','device':device,'checkpoint_sha256':QWEN35_FILE_SHA256,'token_ids':TOKEN_IDS,'context':context,
          'precision':'FLM Q4_K main projections, FP32 activations and recurrent state, FP16 KV cache; independent FP64 reference with FP16 KV',
          'rtol':RTOL,'atol':ATOL,'kv_comparison':'one adjacent FP16 value plus the FP32 tolerance',
          'max_abs_errors_by_token_and_layer':errors,'warm_final_state_errors':warm_states,'cleared_kv_errors':cleared,
          'token_two_max_abs_effect_of_clearing_first_kv':effect,'output_sha256':[hashlib.sha256(a).hexdigest() for a in outputs],**counts,
          'timing':'warm two-token prefix, position 0 then 1, both final FP32 readbacks included',
          'wall_s':times,'median_pair_s':statistics.median(times)}

def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--model',type=pathlib.Path,default=pathlib.Path.home()/'.config/flm/models/Qwen3.5-2B-NPU2/model.q4nx')
  parser.add_argument('--device',choices=('CPU','XDNA'),default='XDNA')
  parser.add_argument('--depth',type=int,choices=range(4,25,4),default=4)
  parser.add_argument('--context',type=int,default=8)
  parser.add_argument('--repeats',type=int,default=5)
  parser.add_argument('--output',type=pathlib.Path)
  args = parser.parse_args()
  if not 2<=args.context<=262144 or args.repeats<1: parser.error('context must be 2..262144 and repeats must be positive')
  if args.output and args.model.resolve()==args.output.resolve(): parser.error('checkpoint and report paths must differ')
  report = json.dumps(run(args.model,args.device,args.repeats,args.context,args.depth),indent=2)
  if args.output: args.output.write_text(report+'\n')
  print(report)

if __name__=='__main__': main()
