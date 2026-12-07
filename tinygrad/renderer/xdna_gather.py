"""Bounded masked row gather: the NPU requests rows, the host transports bytes."""
import json
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import round_up
from tinygrad.uop.ops import Ops, UOp

def gather_layout(shape):
  tokens,_,width = shape
  rows,cols = min(tokens,4),min(width,512)
  return rows,cols,round_up(128+rows*cols*4,64)

def validate_gather(meta):
  if set(meta) != {'gather','params','size'}: raise ValueError('invalid XDNA gather metadata')
  g = meta['gather']
  if not isinstance(g,dict) or set(g) != {'shape','roles'}: raise ValueError('invalid gather plan')
  for key in ('shape','roles'):
    if not isinstance(g[key],list) or len(g[key]) != 3 or any(type(v) is not int for v in g[key]): raise ValueError('invalid gather integers')
  t,v,d = g['shape']
  if min(t,v,d) < 1 or max(t*d,v*d) >= 2**31 or set(g['roles']) != {0,1,2}: raise ValueError('invalid gather bounds')
  if type(meta['size']) is not int or meta['size'] != gather_layout(g['shape'])[2]: raise ValueError('invalid gather packet size')
  if not isinstance(meta['params'],list) or len(meta['params']) != 3: raise ValueError('invalid gather parameters')
  for role,size,write in zip(g['roles'],(t*d*4,t*4,v*d*4),(True,False,False)):
    p = meta['params'][role]
    if (not isinstance(p,dict) or set(p) != {'buffer_size','scalar','write'} or type(p['buffer_size']) is not int or
        p['buffer_size'] != size or p['scalar'] is not False or p['write'] is not write): raise ValueError('invalid gather storage')

def match_gather(uops:list[UOp]):
  params = [u for u in uops if u.op is Ops.PARAM]
  loads = [u for u in uops if u.op is Ops.LOAD]
  stores = [u for u in uops if u.op is Ops.STORE]
  ranges = [u for u in uops if u.op is Ops.RANGE]
  if len(params) != 3 or len(loads) != 2 or len(stores) != 1 or len(ranges) not in (1,2): return None
  if any(u.op in (Ops.IF,Ops.BUFFER,Ops.BACKEDGE,Ops.CALL,Ops.BARRIER,Ops.SPECIAL) for u in uops): return None
  if any(p.addrspace != AddrSpace.GLOBAL for p in params): return None
  ids,value = loads
  store = stores[0]
  if ids.dtype != dtypes.int32 or value.dtype != dtypes.float32 or len(store.src) != 2 or store.src[1] is not value: return None
  if len(ids.src) != 1 or len(value.src) != 3 or value.src[1].vmin != 0 or value.src[1].vmax != 0: return None
  if any(u.op is not Ops.INDEX or len(u.src) != 2 or u.src[0] not in params for u in (ids.src[0],value.src[0],store.src[0])): return None
  out,idx,table = store.src[0].src[0],ids.src[0].src[0],value.src[0].src[0]
  if len({out,idx,table}) != 3 or (out.dtype,idx.dtype,table.dtype) != (dtypes.float32,dtypes.int32,dtypes.float32): return None
  tokens = idx.max_numel()
  if tokens < 1: return None
  width,rem = divmod(out.max_numel(),tokens)
  if rem or width < 2: return None
  vocab,rem = divmod(table.max_numel(),width)
  if rem: return None
  if len(ranges) != (2 if tokens > 1 else 1): return None
  if any(r.dtype != dtypes.int32 or r.src[0].vmin != b or r.src[0].vmax != b for r,b in zip(ranges,([tokens] if tokens > 1 else [])+[width])):
    return None
  token,channel = (ranges[0] if tokens > 1 else UOp.const(0,dtypes.int32)),ranges[-1]
  def equal(a,b):
    diff = (a-b).simplify()
    return diff.vmin == diff.vmax == 0
  if not equal(ids.src[0].src[1],token) or not equal(store.src[0].src[1],token*width+channel): return None
  if not equal(value.src[0].src[1],ids*width+channel): return None
  if value.src[2].simplify() is not ((ids.const_like(-1)<ids)&(ids<ids.const_like(vocab))).simplify(): return None
  stack = []
  for u in uops:
    if u.op is Ops.RANGE: stack.append(u)
    if u is store or u is value:
      if stack != ranges: return None
    if u is ids and stack != ranges[:-1]: return None
    if u.op is Ops.END:
      if len(u.src) != 2 or not stack or stack.pop() is not u.src[1]: return None
  if stack: return None
  meta = {'gather':{'shape':[tokens,vocab,width],'roles':[params.index(p) for p in (out,idx,table)]},
          'params':[{'buffer_size':p.max_numel()*4,'scalar':False,'write':p is out} for p in params],
          'size':gather_layout((tokens,vocab,width))[2]}
  try: validate_gather(meta)
  except ValueError: return None
  return meta

def render_gather(meta):
  rows,cols,size = gather_layout(meta['gather']['shape'])
  source = f'''static int selected[{rows}];
void tinygrad_kernel(const unsigned char *in, unsigned char *out) {{
  const unsigned int *h = (const unsigned int*)in;
  for (unsigned int i=0; i<{size}; i++) out[i]=0;
  if (h[0] == 0) {{
    const int *ids = (const int*)(in+64);
    for (unsigned int r=0; r<h[1]; r++) {{
      selected[r] = ids[r]>=0 && ids[r]<{meta['gather']['shape'][1]} ? ids[r] : -1;
      ((int*)out)[r] = selected[r];
    }}
  }} else {{
    const unsigned int *data = (const unsigned int*)(in+128);
    for (unsigned int r=0; r<h[1]; r++)
      for (unsigned int c=0; c<h[2]; c++)
        ((unsigned int*)out)[r*{cols}+c] = selected[r]>=0 ? data[r*{cols}+c] : 0;
  }}
}}
'''
  return json.dumps({**meta,'source':source},sort_keys=True)
