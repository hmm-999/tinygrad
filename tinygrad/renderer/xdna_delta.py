"""One-token gated delta update. Outputs are independent buffers so a replay can consume the previous state."""
import functools, json
from tinygrad.dtype import dtypes
from tinygrad.helpers import Target, prod
from tinygrad.renderer import Estimates
from tinygrad.renderer.xdna_delta_design import delta_design, delta_source
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp

# Tinygrad parameter order is new state, attention result, controls, old state.
STATE_SHAPE = (16,128,128)
DELTA_SHAPES = (STATE_SHAPE,(16,128),(16,387),STATE_SHAPE)

def delta_metadata() -> dict:
  return {'gated_delta':list(STATE_SHAPE),
          'params':[{'buffer_size':prod(shape)*4,'scalar':False,'write':i<2} for i,shape in enumerate(DELTA_SHAPES)]}

def validate_delta(meta:dict):
  expected = delta_metadata()
  if (meta != expected or any(type(n) is not int for n in meta['gated_delta']) or
      any(type(p['buffer_size']) is not int or type(p['write']) is not bool or p['scalar'] is not False for p in meta['params'])):
    raise ValueError('invalid XDNA gated delta metadata')

@functools.cache
def _delta_program(new_state:UOp, core:UOp, controls:UOp, old_state:UOp) -> UOp:
  meta = delta_metadata()
  params = tuple(p.base for p in (new_state,core,controls,old_state))
  estimates = Estimates(ops=7*prod(STATE_SHAPE)+2*prod(DELTA_SHAPES[1]),mem=sum(p['buffer_size'] for p in meta['params']))
  sink = UOp.sink(*params,arg=KernelInfo('xdna_gated_delta_step',estimates=estimates))
  info = ProgramInfo(params=params,globals=(0,1,2,3),outs=(0,1),ins=(2,3),target=Target('XDNA',arch='aie2p'))
  spec = json.dumps({**meta,'source':delta_source(*STATE_SHAPE),'design':delta_design(*STATE_SHAPE)},sort_keys=True)
  return UOp(Ops.PROGRAM,src=(sink,UOp(Ops.LINEAR,src=tuple(sink.toposort())),UOp(Ops.SOURCE,arg=spec)),arg=info)

def delta_step(controls:Tensor, old_state:Tensor) -> tuple[Tensor,Tensor]:
  """Update 16 FP32 [V,K] head states. Per-head controls contain q, k, v, decay, beta and reset, in that order."""
  if not isinstance(controls.device,str) or controls.device.split(':')[0] != 'XDNA' or old_state.device != controls.device:
    raise ValueError('XDNA gated delta needs both inputs on the same XDNA device')
  if any(t.dtype != dtypes.float32 or t.shape != shape or t.uop.contiguous_view_offset() is None
         for t,shape in zip((controls,old_state),DELTA_SHAPES[2:])):
    raise ValueError('XDNA gated delta needs contiguous FP32 controls [16,387] and old state [16,128,128]')
  state,core = (Tensor.empty(*shape,device=controls.device,dtype=dtypes.float32) for shape in DELTA_SHAPES[:2])
  state,core,_,_ = state.custom_kernel(core,controls.contiguous(),old_state.contiguous(),fxn=_delta_program)
  return state,core
