"""A direct driver probe and a small NPU training example. See docs/developer/xdna.md."""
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

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--probe', action='store_true', help='query the driver without compiling a kernel')
  parser.add_argument('--steps', type=int, default=200)
  args = parser.parse_args()
  if args.steps < 1: parser.error('--steps must be positive')
  probe() if args.probe else train(args.steps)
