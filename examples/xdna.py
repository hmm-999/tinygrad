"""Direct driver probe, streamed matrix multiplication, and NPU training. See docs/developer/xdna.md."""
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
  from tinygrad.renderer.xdna_gemm import gemm_layout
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
    submissions = ((m+tm-1)//tm)*((n+tn-1)//tn)*((k+tk-1)//tk)
    print(f'[{m},{k}] @ [{k},{n}]: PASS, {elapsed:.3f}s replay incl. staging/readback, '
          f'{submissions} submissions, {size} byte packets, max error {np.max(np.abs(actual-reference)):.3g}',flush=True)

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument('--probe', action='store_true', help='query the driver without compiling a kernel')
  mode.add_argument('--matmul', action='store_true', help='validate streamed model-sized matrix multiplication')
  parser.add_argument('--steps', type=int, default=200)
  args = parser.parse_args()
  if args.steps < 1: parser.error('--steps must be positive')
  if args.probe: probe()
  elif args.matmul: matmul()
  else: train(args.steps)
