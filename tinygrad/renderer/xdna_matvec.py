"""Group independent FP32 dot products with a shared, runtime-length prefix."""
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.renderer.xdna_gemm import MAX_GEMM_BATCH, gemm_layout, gemm_output_size, match_dot
from tinygrad.renderer.xdna_window import difference_bounds, expression, expression_bounds, normalize_index
from tinygrad.uop.ops import Ops, UOp

def validate_matvec(meta):
  if set(meta) != {'matvec','params','size','output_size','batch'}: raise ValueError('invalid XDNA matvec metadata')
  g,params = meta['matvec'],meta['params']
  if not isinstance(g,dict) or set(g) != {'shape','roles','bases'}: raise ValueError('invalid XDNA matvec plan')
  if not isinstance(g['shape'],list) or len(g['shape']) != 3 or any(type(v) is not int or not 0<v<2**31 for v in g['shape']):
    raise ValueError('invalid XDNA matvec dimensions')
  groups,n,k = g['shape']
  shape = (1,n,k)
  if (type(meta['batch']) is not int or not 1 <= meta['batch'] <= MAX_GEMM_BATCH or
      type(meta['size']) is not int or meta['size'] != gemm_layout(shape)[-1] or
      type(meta['output_size']) is not int or meta['output_size'] != gemm_output_size(shape)): raise ValueError('invalid XDNA matvec packet')
  if (not isinstance(g['roles'],list) or len(g['roles']) != 4 or any(type(i) is not int for i in g['roles']) or set(g['roles']) != set(range(4)) or
      not isinstance(params,list) or len(params) != 4 or not isinstance(g['bases'],list) or len(g['bases']) != 2):
    raise ValueError('invalid XDNA matvec operands')
  a,b,c,pos = g['roles']
  for i,p in enumerate(params):
    if (not isinstance(p,dict) or set(p) != {'scalar','write','buffer_size'} or p['scalar'] is not (i==pos) or p['write'] is not (i==c) or
        type(p['buffer_size']) is not int or p['buffer_size'] <= 0 or p['buffer_size']%4): raise ValueError('invalid XDNA matvec parameter')
  if params[pos]['buffer_size'] != 4 or groups*n > 2**31 or params[c]['buffer_size'] != groups*n*4:
    raise ValueError('invalid XDNA matvec output or position')
  for base,role,span in zip(g['bases'],(a,b),(k,k*n)):
    lo,hi = expression_bounds(base,[],[(0,groups-1)])
    if lo < 0 or hi+span > min(2**31,params[role]['buffer_size']//4): raise ValueError('XDNA matvec access outside buffer')

def match_matvec(uops:list[UOp]):
  from tinygrad.renderer.xdna import affine_stride
  params = [p for p in uops if p.op is Ops.PARAM]
  ranges = [r for r in uops if r.op is Ops.RANGE]
  if len(params) != 4 or len(ranges) != 3: return None
  buffers = [p for p in params if p.addrspace == AddrSpace.GLOBAL and p.dtype == dtypes.float32]
  scalars = [p for p in params if p.addrspace == AddrSpace.ALU and p.dtype == dtypes.int32]
  if len(buffers) != 3 or len(scalars) != 1: return None
  pos = scalars[0]
  h,col,red = ranges
  bound = red.src[0].without_after
  if (pos.vmin != 0 or not 0 < pos.vmax < 2**31-1 or any(r.dtype != dtypes.int32 for r in ranges) or
      any(r.src[0].vmin != r.src[0].vmax or not 1 < r.src[0].vmax < 2**31 for r in (h,col)) or
      bound.op is not Ops.ADD or set(bound.src) != {pos,pos.const_like(1)}): return None
  if (dot:=match_dot(uops,buffers,ranges)) is None: return None
  outers,stores,loads,width = dot
  init,update,out = stores
  if (outers != [h,col] or width != 4 or init.src[1] is not UOp.const(0.0,dtypes.float32) or any(len(u.src) != 2 for u in stores) or
      any(len(u.src) != 2 or u.max_numel() != 1 for u in uops if u.op is Ops.INDEX)):
    return None
  groups,n,k = int(h.src[0].vmax),int(col.src[0].vmax),int(pos.vmax)+1
  try:
    if difference_bounds(normalize_index(out.src[0].src[1]),h*n+col) != (0,0): return None
    # Keep the group base symbolic (e.g. several query heads share a KV
    # head). Within a group we require a contiguous vector and row-major matrix.
    operands = {}
    for load in loads:
      idx = normalize_index(load.src[0].src[1])
      strides = (affine_stride(idx,col),affine_stride(idx,red))
      base = idx.substitute({col:col.const_like(0),red:red.const_like(0)},walk=True).simplify()
      operands[strides] = load,expression(base,{h:['axis',0]})
    if (0,1) not in operands or (1,n) not in operands: return None
    (a,abase),(b,bbase) = operands[(0,1)],operands[(1,n)]
    # The tile computes acc + (a*b) in source order, including signed zero.
    if update.src[1].src[1].op is not Ops.MUL or update.src[1].src[1].src != (a,b): return None
    roles = [params.index(p) for p in (a.src[0].src[0],b.src[0].src[0],out.src[0].src[0],pos)]
    meta = {'matvec':{'shape':[groups,n,k],'bases':[abase,bbase],'roles':roles},
            'params':[{'buffer_size':p.max_numel()*4,'scalar':p is pos,'write':i==roles[2]} for i,p in enumerate(params)],
            'size':gemm_layout((1,n,k))[-1],'output_size':gemm_output_size((1,n,k)),'batch':MAX_GEMM_BATCH}
    validate_matvec(meta)
    return meta
  except (NotImplementedError,ValueError): return None
