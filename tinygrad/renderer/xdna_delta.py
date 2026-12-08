"""One-token gated delta update with either a fresh output state or a persistent read/write state."""
import functools, json
from tinygrad.dtype import dtypes
from tinygrad.helpers import Target, getenv, prod
from tinygrad.renderer import Estimates
from tinygrad.renderer.xdna_delta_design import delta_design, delta_source
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp

# Tinygrad parameter order is new state, attention result, controls, old state.
STATE_SHAPE = (16,128,128)
DELTA_SHAPES = (STATE_SHAPE,(16,128),(16,387),STATE_SHAPE)

def delta_metadata(inplace:bool=False, cores:int=1) -> dict:
  if type(cores) is not int or cores not in (1,4): raise ValueError('XDNA gated delta requires one or four cores')
  shapes = DELTA_SHAPES[:3] if inplace else DELTA_SHAPES
  return {'gated_delta':list(STATE_SHAPE),**({'inplace':True} if inplace else {}),**({'cores':cores} if cores!=1 else {}),
          'params':[{'buffer_size':prod(shape)*4,'scalar':False,'write':i<2} for i,shape in enumerate(shapes)]}

def validate_delta(meta:dict):
  expected = delta_metadata(meta.get('inplace') is True,meta.get('cores',1))
  if (meta != expected or any(type(n) is not int for n in meta['gated_delta']) or
      any(type(p['buffer_size']) is not int or type(p['write']) is not bool or p['scalar'] is not False for p in meta['params'])):
    raise ValueError('invalid XDNA gated delta metadata')

@functools.cache
def _delta_program(new_state:UOp, core:UOp, controls:UOp, old_state:UOp|None=None, *, cores:int) -> UOp:
  inplace = old_state is None
  meta = delta_metadata(inplace,cores)
  params = tuple(p.base for p in (new_state,core,controls,old_state) if p is not None)
  estimates = Estimates(ops=7*prod(STATE_SHAPE)+2*prod(DELTA_SHAPES[1]),mem=sum(prod(shape)*4 for shape in DELTA_SHAPES))
  sink = UOp.sink(*params,arg=KernelInfo('xdna_gated_delta_step',estimates=estimates))
  info = ProgramInfo(params=params,globals=tuple(range(len(params))),outs=(0,1),ins=(0,2) if inplace else (2,3),target=Target('XDNA',arch='aie2p'))
  spec = json.dumps({**meta,'source':delta_source(*STATE_SHAPE),'design':delta_design(*STATE_SHAPE,cores=cores)},sort_keys=True)
  return UOp(Ops.PROGRAM,src=(sink,UOp(Ops.LINEAR,src=tuple(sink.toposort())),UOp(Ops.SOURCE,arg=spec)),arg=info)

def delta_step(controls:Tensor, old_state:Tensor, *, inplace:bool=False) -> tuple[Tensor,Tensor]:
  """Update 16 FP32 [V,K] head states. With inplace=True both the returned state and readout depend on the write to old_state."""
  if not isinstance(controls.device,str) or controls.device.split(':')[0] != 'XDNA' or old_state.device != controls.device:
    raise ValueError('XDNA gated delta needs both inputs on the same XDNA device')
  if any(t.dtype != dtypes.float32 or t.shape != shape or t.uop.contiguous_view_offset() is None
         for t,shape in zip((controls,old_state),DELTA_SHAPES[2:])):
    raise ValueError('XDNA gated delta needs contiguous FP32 controls [16,387] and old state [16,128,128]')
  core = Tensor.empty(*DELTA_SHAPES[1],device=controls.device,dtype=dtypes.float32)
  program = functools.partial(_delta_program,cores=getenv("XDNA_DELTA_CORES",4))
  if inplace:
    view = old_state.uop.contiguous_view()
    if view is None or not view[0].has_buffer_identity(after_ok=True): raise ValueError('in-place XDNA gated delta requires a state buffer')
    # STAGE lowers a contiguous slice to its byte-offset buffer argument. Keep
    # the original view on the result so another lazy update can reuse it.
    state,core,_ = old_state.contiguous().custom_kernel(core,controls.contiguous(),fxn=program)
    return Tensor(old_state.uop.after(state.uop.src[1])),core
  state = Tensor.empty(*STATE_SHAPE,device=controls.device,dtype=dtypes.float32)
  state,core,_,_ = state.custom_kernel(core,controls.contiguous(),old_state.contiguous(),fxn=program)
  return state,core
