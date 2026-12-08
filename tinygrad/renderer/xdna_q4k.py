"""Single-token XDNA projection from FLM's packed 32-row, 256-column Q4_K tiles."""
import functools, json, pathlib
from tinygrad.dtype import dtypes
from tinygrad.helpers import Target, all_int
from tinygrad.renderer import Estimates
from tinygrad.renderer.xdna_q4k_design import q4k_core_count, q4k_design
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp

def q4k_metadata(n:int, k:int, cores:int|None=None, implementation:str='scalar') -> dict:
  cores = q4k_core_count(n,k,cores)
  if implementation not in ('scalar','vector'): raise ValueError("unknown XDNA Q4_K implementation")
  sizes = (n*4, k*4, (n//32)*(k//256)*4736)
  return {'q4k_gemv':[n,k], 'cores':cores, 'implementation':implementation,
          'params':[{'buffer_size':s,'scalar':False,'write':i==0} for i,s in enumerate(sizes)]}

def validate_q4k(meta:dict):
  if (set(meta)-{'implementation'} != {'q4k_gemv','cores','params'} or type(meta['cores']) is not int or
      not isinstance(dims:=meta['q4k_gemv'],list) or len(dims) != 2):
    raise ValueError("invalid XDNA Q4_K GEMV metadata")
  expected = q4k_metadata(dims[0],dims[1],meta['cores'],meta.get('implementation','scalar'))['params']
  if not isinstance(params:=meta['params'],list) or len(params) != len(expected): raise ValueError("invalid XDNA Q4_K GEMV parameters")
  for p,e in zip(params,expected):
    if (not isinstance(p,dict) or set(p) != set(e) or type(p['buffer_size']) is not int or p['buffer_size'] != e['buffer_size'] or
        p['scalar'] is not False or p['write'] is not e['write']): raise ValueError("invalid XDNA Q4_K GEMV storage")

@functools.cache
def _q4k_program(out:UOp, x:UOp, weights:UOp, *, cores:int, implementation:str) -> UOp:
  n,k = out.max_shape[0],x.max_shape[0]
  meta = q4k_metadata(n,k,cores,implementation)
  support = pathlib.Path(__file__).parents[1]/'runtime/support'
  source = (support/'xdna_q4k.cpp').read_text()
  if implementation == 'vector':
    source = '#define q4k_accumulate q4k_accumulate_scalar\n'+source+'\n#undef q4k_accumulate\n'+(support/'xdna_q4k_vector.cpp').read_text()
  return packed_program(out,x,weights,meta,source,q4k_design(n,k,cores),f"xdna_q4k_gemv_{implementation}_{n}_{k}")

def packed_program(out:UOp, x:UOp, weights:UOp, meta:dict, source:str, design:str, name:str) -> UOp:
  spec = json.dumps({**meta, 'source':source, 'design':design},sort_keys=True)
  params = (out.base,x.base,weights.base)
  estimates = Estimates(ops=2*out.max_shape[0]*x.max_shape[0], mem=sum(p['buffer_size'] for p in meta['params']))
  sink = UOp.sink(*params, arg=KernelInfo(name, estimates=estimates))
  info = ProgramInfo(params=params, globals=(0,1,2), outs=(0,), ins=(1,2), target=Target('XDNA',arch='aie2p'))
  return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR,src=tuple(sink.toposort())), UOp(Ops.SOURCE,arg=spec)), arg=info)

def q4k_gemv(x:Tensor, weights:Tensor, *, cores:int|None=None, implementation:str='vector') -> Tensor:
  """Multiply an FP32 activation by FLM Q4_K tiles. Use implementation='scalar' for scalar FP32 products in feature order."""
  if not isinstance(x.device,str) or x.device.split(':')[0] != 'XDNA' or weights.device != x.device:
    raise ValueError("XDNA Q4_K GEMV needs both operands on the same XDNA device")
  if x.dtype != dtypes.float32 or weights.dtype != dtypes.uint8: raise ValueError("XDNA Q4_K GEMV needs FP32 activation and uint8 packed weights")
  if (not all_int(x.shape) or not all_int(weights.shape) or len(x.shape) != 1 or
      len(weights.shape) != 3 or weights.shape[1:] != (x.shape[0]//256,4736)):
    raise ValueError("XDNA Q4_K GEMV needs an activation [K] and packed tiles [N/32,K/256,4736]")
  n,k = weights.shape[0]*32,x.shape[0]
  if implementation not in ('scalar','vector'): raise ValueError("unknown XDNA Q4_K implementation")
  kernel = functools.partial(_q4k_program,cores=q4k_core_count(n,k,cores),implementation=implementation)
  return Tensor.empty(n, device=x.device, dtype=dtypes.float32).custom_kernel(x.contiguous(), weights.contiguous(), fxn=kernel)[0]
