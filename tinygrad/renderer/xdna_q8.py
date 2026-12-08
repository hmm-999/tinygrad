"""Single-token FP32 projection from FLM's packed Q8_0 vocabulary shards."""
import functools, pathlib
from tinygrad.dtype import dtypes
from tinygrad.helpers import all_int
from tinygrad.renderer.xdna_q4k import packed_program
from tinygrad.renderer.xdna_q4k_design import packed_gemv_design
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import UOp

def q8_metadata(n:int, k:int, implementation:str='scalar') -> dict:
  if type(n) is not int or type(k) is not int or k!=2048 or not 32<=n<=2048 or n%32:
    raise ValueError('XDNA Q8_0 GEMV requires K=2048 and 32 to 2048 outputs in multiples of 32')
  if implementation not in ('scalar','vector'): raise ValueError('unknown XDNA Q8_0 GEMV implementation')
  sizes = (n*4,k*4,(n//32)*(k//256)*8704)
  return {'q8_gemv':[n,k],'implementation':implementation,'params':[{'buffer_size':s,'scalar':False,'write':i==0} for i,s in enumerate(sizes)]}

def validate_q8(meta:dict):
  if not isinstance(dims:=meta.get('q8_gemv'),list) or len(dims)!=2: raise ValueError('invalid XDNA Q8_0 GEMV dimensions')
  expected = q8_metadata(dims[0],dims[1],meta.get('implementation','scalar'))
  if 'implementation' not in meta: expected.pop('implementation')
  if (meta!=expected or any(type(p['buffer_size']) is not int or type(p['write']) is not bool or p['scalar'] is not False for p in meta['params'])):
    raise ValueError('invalid XDNA Q8_0 GEMV storage')

@functools.cache
def _q8_program(out:UOp, x:UOp, weights:UOp, *, implementation:str) -> UOp:
  n,k = out.max_shape[0],x.max_shape[0]
  support = pathlib.Path(__file__).parents[1]/'runtime/support'
  source = (support/'xdna_q8.cpp').read_text()
  if implementation=='vector':
    source = '#define q8_accumulate q8_accumulate_scalar\n'+source+'\n#undef q8_accumulate\n'+(support/'xdna_q8_vector.cpp').read_text()
  return packed_program(out,x,weights,q8_metadata(n,k,implementation),source,
                        packed_gemv_design(n,k,1,8704,'q8'),f'xdna_q8_gemv_{implementation}_{n}_{k}')

def q8_gemv(x:Tensor, weights:Tensor, *, implementation:str='vector') -> Tensor:
  """Project a single FP32 token using checkpoint tiles [N/32,8,8704]. Select 'scalar' for the feature-order FP32 baseline."""
  if not isinstance(x.device,str) or x.device.split(':')[0]!='XDNA' or weights.device!=x.device:
    raise ValueError('XDNA Q8_0 GEMV requires both operands on the same XDNA device')
  if (x.dtype!=dtypes.float32 or x.shape!=(2048,) or weights.dtype!=dtypes.uint8 or not all_int(weights.shape) or
      weights.ndim!=3 or weights.shape[1:]!=(8,8704)):
    raise ValueError('XDNA Q8_0 GEMV requires an FP32 activation [2048] and uint8 packed tiles [N/32,8,8704]')
  n = weights.shape[0]*32
  q8_metadata(n,2048,implementation)
  kernel = functools.partial(_q8_program,implementation=implementation)
  return Tensor.empty(n,device=x.device,dtype=dtypes.float32).custom_kernel(x.contiguous(),weights.contiguous(),fxn=kernel)[0]
