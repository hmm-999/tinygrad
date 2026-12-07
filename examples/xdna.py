"""Direct driver probe, matrix and transformer validation, and NPU training. See docs/developer/xdna.md."""
import argparse
from tinygrad.runtime.support.xdna import XDNA, Firmware, Clocks

def probe():
  with XDNA() as dev:
    firmware, clocks = dev.query(8,Firmware), dev.query(3,Clocks)
    print(f"AIE {dev.metadata.version.major}.{dev.metadata.version.minor}: "
          f"{dev.metadata.cols} columns, {dev.metadata.core.row_count} compute rows")
    print(f"Firmware {firmware.major}.{firmware.minor}.{firmware.patch}.{firmware.build}; "
          f"NPU clock {clocks.h_clock.freq_mhz} MHz")
    buf = dev.alloc(4096)
    buf.write(b'hello from Python')
    assert buf.read(17) == b'hello from Python'
    buf.close()
    print("Raw GET_INFO, CREATE_BO, GET_BO_INFO, mmap and GEM_CLOSE work.")

def train(steps:int):
  from tinygrad import Tensor, TinyJit
  Tensor.manual_seed(4)
  x = Tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]],device='XDNA')
  y = Tensor([[0.],[1.],[1.],[0.]],device='XDNA')
  w1 = (Tensor.randn(2,8,device='XDNA')*0.5).realize()
  b1 = Tensor.zeros(8,device='XDNA').contiguous().realize()
  w2 = (Tensor.randn(8,1,device='XDNA')*0.5).realize()
  b2 = Tensor.zeros(1,device='XDNA').contiguous().realize()
  params = [w1,b1,w2,b2]

  @TinyJit
  def step():
    loss = (((x@w1+b1).tanh()@w2+b2-y)**2).mean()
    gradients = loss.gradient(*params)
    loss.realize()
    # Compute every update before assigning any weight; all gradients use the
    # same parameter values. TinyJit captures these NPU dispatches for replay.
    updates = [(p-0.15*g).realize() for p,g in zip(params,gradients)]
    for p,v in zip(params,updates): p.assign(v).realize()
    return loss

  for i in range(steps):
    loss = step().item()
    if i%20 == 0 or i == steps-1: print(f"step {i:3d}: XOR mean squared error {loss:.6f}", flush=True)
  print("predictions:", ((x@w1+b1).tanh()@w2+b2).flatten().tolist())

def matmul():
  import time
  import numpy as np
  from tinygrad import Tensor, TinyJit
  from tinygrad.renderer.xdna_gemm import MAX_GEMM_BATCH, gemm_layout
  rng = np.random.default_rng(42)
  # SmolLM2-135M's feed-forward projection, for one token and a 16-token prompt.
  for m,k,n in ((1,576,1536),(16,576,1536),(5,129,67)):
    a,b = rng.normal(size=(m,k)).astype(np.float32),rng.normal(size=(k,n)).astype(np.float32)
    ta,tb = Tensor(a,device='XDNA').realize(),Tensor(b,device='XDNA').realize()
    @TinyJit
    def run(a,b): return (a@b).realize()
    for _ in range(2): run(ta,tb)  # Compile, then capture before timing replay.
    start = time.perf_counter()
    actual = run(ta,tb).numpy()
    elapsed = time.perf_counter()-start
    reference = a@b
    np.testing.assert_allclose(actual,reference,rtol=3e-4,atol=2e-4)
    tm,tn,tk,_,_,size = gemm_layout((m,n,k))
    packets = ((m+tm-1)//tm)*((n+tn-1)//tn)*((k+tk-1)//tk)
    submissions = (packets+MAX_GEMM_BATCH-1)//MAX_GEMM_BATCH
    print(f'[{m},{k}] @ [{k},{n}]: PASS, {elapsed:.3f}s replay incl. staging/readback, '
          f'{submissions} matrix submissions, {packets} packets of {size} bytes, max error {np.max(np.abs(actual-reference)):.3g}',flush=True)

def transformer(max_context=16, prefill=4, kv_dtype='float16'):
  """Check the existing transformer implementation, using identical random CPU/NPU weights."""
  import time
  import numpy as np
  from tinygrad import Tensor, TinyJit, UOp, Context, dtypes
  from tinygrad.llm.model import TransformerBlock, TransformerConfig
  from tinygrad.nn.state import get_state_dict
  cfg = TransformerConfig(num_blocks=1,dim=576,hidden_dim=1536,n_heads=9,n_kv_heads=3,norm_eps=1e-5,vocab_size=49152,
                          head_dim=64,rope_theta=100000.,rope_dim=64,v_head_dim=64,max_context=max_context)
  if prefill < 1 or max_context < prefill+4: raise ValueError('context must fit the prefill and four decode inputs')
  if kv_dtype not in ('float16','float32'): raise ValueError('cache dtype must be float16 or float32')
  rng = np.random.default_rng(29)
  with Context(DEV='CPU'):
    cpu = TransformerBlock(cfg)
    weights = {n:(rng.uniform(0.8,1.2,v.shape) if v.ndim == 1 else rng.normal(size=v.shape)/np.sqrt(v.shape[-1])).astype(np.float32)
               for n,v in get_state_dict(cpu).items()}
    for n,v in get_state_dict(cpu).items(): v.replace(Tensor(weights[n],device='CPU')).realize()
  with Context(DEV='XDNA'):
    npu = TransformerBlock(cfg)
    for n,v in get_state_dict(npu).items(): v.replace(Tensor(weights[n],device='XDNA')).realize()
  for block,device in ((cpu,'CPU'),(npu,'XDNA')):
    with Context(DEV=device):
      block._init_state(Tensor.empty(1,prefill,cfg.dim,device=device))
      block.cache_kv = block.cache_kv.cast(getattr(dtypes,kv_dtype)).realize()
  @TinyJit
  def decode(x,pos): return npu(x,(pos,))[0].realize()

  # Includes JIT capture/replay, the final cache slot, and reuse from position 0.
  # The gap before the final slot remains zero on both devices; it is a bounds test.
  previous = np.zeros((2,1,3,max_context,64),dtype=kv_dtype)
  for pos,tokens in ((0,prefill),*((prefill+i,1) for i in range(4)),(max_context-1,1),(0,prefill)):
    a = rng.normal(size=(1,tokens,576)).astype(np.float32)
    with Context(DEV='CPU'): expected = cpu(Tensor(a,device='CPU'),(pos,))[0].numpy()
    with Context(DEV='XDNA'):
      x = Tensor(a,device='XDNA').realize()
      start = time.perf_counter()
      actual = (npu(x,(pos,))[0] if tokens != 1 else decode(x,UOp.variable('pos',0,max_context-1).bind(pos))).numpy()
      elapsed = time.perf_counter()-start
      cache = npu.cache_kv.numpy()
    np.testing.assert_allclose(actual,expected,rtol=3e-4,atol=3e-4,equal_nan=False)
    np.testing.assert_allclose(cache,cpu.cache_kv.numpy(),rtol=1e-3,atol=1e-3,equal_nan=False)
    np.testing.assert_array_equal(cache[:,:,:,:pos],previous[:,:,:,:pos])
    np.testing.assert_array_equal(cache[:,:,:,pos+tokens:],previous[:,:,:,pos+tokens:])
    previous = cache.copy()
    print(f'block position {pos:2d}, {tokens} token(s): PASS, {elapsed:.3f}s incl. compile/staging/readback, '
          f'max error {np.max(np.abs(actual-expected)):.3g}; KV cache PASS',flush=True)

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument('--probe', action='store_true', help='query the driver without compiling a kernel')
  mode.add_argument('--matmul', action='store_true', help='validate streamed model-sized matrix multiplication')
  mode.add_argument('--transformer', action='store_true', help='validate a complete transformer block and KV-cache decode against CPU')
  parser.add_argument('--steps', type=int, default=200)
  parser.add_argument('--max-context', type=int, default=16, help='cache capacity for --transformer')
  parser.add_argument('--prefill', type=int, default=4, help='prefill token count for --transformer')
  parser.add_argument('--kv-dtype', choices=('float16','float32'), default='float16', help='cache storage for --transformer')
  args = parser.parse_args()
  if args.steps < 1: parser.error('--steps must be positive')
  if args.probe: probe()
  elif args.matmul: matmul()
  elif args.transformer: transformer(args.max_context,args.prefill,args.kv_dtype)
  else: train(args.steps)
