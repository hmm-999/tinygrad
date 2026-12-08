"""Recognize typed matmuls with float32 accumulation and bounded streaming tiles."""
import itertools, json
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ceildiv, getenv, prod, round_up
from tinygrad.uop.ops import Ops, UOp

MAX_GEMM_BATCH = 16
DIRECT_GEMM_COLS = 32
BF16_SAFE_MIN,BF16_SAFE_MAX = 0x2000,0x5f7f

def gemm_input_itemsize(g):
  if 'input_dtype' not in g: return 4
  if g['input_dtype'] != 'bfloat16': raise ValueError('invalid GEMM input dtype')
  return 2

def gemm_layout(shape, input_itemsize=4, tile_k=64):
  if type(input_itemsize) is not int or input_itemsize not in (2,4): raise ValueError('invalid GEMM input itemsize')
  if type(tile_k) is not int or tile_k not in ((64,192) if input_itemsize == 2 else (64,)): raise ValueError('invalid GEMM K tile')
  m, n, k = shape
  tm, tn, tk = min(4,m), min(32,n), min(tile_k,k)
  aoff = 64
  boff = round_up(aoff+tm*tk*input_itemsize,64)
  return tm, tn, tk, aoff, boff, round_up(max(boff+tk*tn*input_itemsize,tm*tn*4),64)

def gemm_output_size(shape): return round_up(min(4,shape[0])*min(32,shape[1])*4,64)

def direct_gemm_eligible(meta:dict) -> bool:
  """Layout restrictions in addition to validate_gemm's bounds and signature checks."""
  g = meta['gemm']
  m,n,k = g['shape']
  tn,tk = DIRECT_GEMM_COLS,g.get('tile_k',64)
  # The full activation resides in one <=16 KiB FIFO. A 32-channel weight tile fits in one bank for either depth.
  if (g.get('input_dtype') != 'bfloat16' or tk not in (64,192) or 'k_axes' in g or g['bases'] != [0,0] or
      not 1 <= m <= 4 or not tn <= n <= 6144 or n%tn or not 192 <= k <= 2048 or k%tk): return False
  (am,ak),bs = g['strides']
  return ((am == k or (m == 1 and am == 0)) and ak == 1 and bs == [1,k] and
          all(meta['params'][p]['buffer_size']==size for p,size in zip(g['roles'],(m*k*2,n*k*2,m*n*4))))

def validate_gemm(meta):
  if set(meta)-{'output_size','direct_gemm'} != {'gemm','params','size','batch'}: raise ValueError('invalid XDNA GEMM metadata')
  if type(meta['batch']) is not int or not 1 <= meta['batch'] <= MAX_GEMM_BATCH: raise ValueError('invalid GEMM batch size')
  g, params = meta['gemm'], meta['params']
  if not isinstance(g,dict) or set(g)-{'k_axes','input_dtype','tile_k','compute_tiles'} != {'shape','roles','strides','bases'}:
    raise ValueError('invalid GEMM plan')
  input_itemsize = gemm_input_itemsize(g)
  def integers(v, length, low=0):
    return isinstance(v,list) and len(v) == length and all(type(x) is int and low <= x < 2**31 for x in v)
  if not integers(g['shape'],3,1) or not integers(g['roles'],3) or set(g['roles']) != {0,1,2}: raise ValueError('invalid GEMM dimensions')
  if not integers(g['bases'],2) or not isinstance(g['strides'],list) or len(g['strides']) != 2 or \
      not all(integers(s,2) for s in g['strides']): raise ValueError('invalid GEMM strides')
  if type(meta['size']) is not int or meta['size'] != gemm_layout(g['shape'],input_itemsize,g.get('tile_k',64))[-1]:
    raise ValueError('invalid GEMM packet size')
  if 'output_size' in meta and (input_itemsize != 2 or type(meta['output_size']) is not int or meta['output_size'] != gemm_output_size(g['shape'])):
    raise ValueError('invalid GEMM output packet size')
  if 'compute_tiles' in g and (type(g['compute_tiles']) is not int or g['compute_tiles'] != 2 or 'output_size' not in meta or meta['batch']%2):
    raise ValueError('two-tile GEMM requires compact BF16 outputs and an even batch')
  if not isinstance(params,list) or len(params) != 3: raise ValueError('invalid GEMM parameters')
  a,b,c = g['roles']
  for i,p in enumerate(params):
    if not isinstance(p,dict) or set(p) != {'buffer_size','scalar','write'}: raise ValueError('invalid GEMM parameter')
    itemsize = 4 if i == c else input_itemsize
    if type(p['buffer_size']) is not int or p['buffer_size'] <= 0 or p['buffer_size']%itemsize: raise ValueError('invalid GEMM storage size')
    if p['scalar'] is not False or p['write'] is not (i == c): raise ValueError('invalid GEMM argument flags')
  m,n,k = g['shape']
  axes = reduction_axes(g)
  if (not isinstance(axes,list) or not axes or not all(integers(s,3) and s[0] > 0 for s in axes) or
      prod(s[0] for s in axes) != k or axes[-1][1:] != [g['strides'][0][1],g['strides'][1][0]]):
    raise ValueError('invalid GEMM reduction axes')
  if params[c]['buffer_size'] != m*n*4: raise ValueError('invalid GEMM output size')
  for i,(role,dim,stride,base) in enumerate(zip((a,b),(m,n),(g['strides'][0][0],g['strides'][1][1]),g['bases'])):
    if (base+(dim-1)*stride+sum((d-1)*s[i] for d,*s in axes)+1)*input_itemsize > params[role]['buffer_size']:
      raise ValueError('GEMM access outside buffer')
  if 'direct_gemm' in meta:
    if meta['direct_gemm'] is not True or g.get('compute_tiles',1) != 1 or not direct_gemm_eligible(meta):
      raise ValueError('invalid XDNA direct GEMM layout')

def reduction_axes(g): return g.get('k_axes',[[g['shape'][2],g['strides'][0][1],g['strides'][1][0]]])

def gemm_packet_count(g):
  tm,tn,tk,*_ = gemm_layout(g['shape'],gemm_input_itemsize(g),g.get('tile_k',64))
  axes = reduction_axes(g)
  # An unpaired final column block occupies an idle slot on the other core.
  columns = round_up(ceildiv(g['shape'][1],tn),g.get('compute_tiles',1))
  return ceildiv(g['shape'][0],tm)*columns*prod(d for d,_,_ in axes[:-1])*ceildiv(axes[-1][0],tk)

def reduction_tiles(g, tk):
  axes = reduction_axes(g)
  for indices in itertools.product(*(range(d) for d,_,_ in axes[:-1])):
    a = sum(i*s[1] for i,s in zip(indices,axes))
    b = sum(i*s[2] for i,s in zip(indices,axes))
    depth,ak,bk = axes[-1]
    for k in range(0,depth,tk):
      yield a+k*ak,b+k*bk,min(tk,depth-k),not any(indices) and k == 0

def match_dot(uops:list[UOp], params:list[UOp], ranges:list[UOp]) -> tuple[list[UOp],list[UOp],list[UOp],int]|None:
  """Find a register accumulator reset, multiply-add loop, and final global store."""
  buffers = [u for u in uops if u.op is Ops.BUFFER]
  stores = [u for u in uops if u.op is Ops.STORE]
  loads = [u for u in uops if u.op is Ops.LOAD and u.src[0].addrspace == AddrSpace.GLOBAL]
  if len(buffers) != 1 or len(ranges) < 2 or len(stores) != 3 or len(loads) != 2: return None
  acc = buffers[0]
  if acc.dtype != dtypes.float32 or acc.addrspace != AddrSpace.REG or acc.max_numel() != 1: return None
  if any(u.op in (Ops.IF,Ops.BACKEDGE,Ops.CALL,Ops.BARRIER,Ops.SPECIAL) for u in uops): return None
  def index(u, buf):
    u = u.without_after
    return u.op is Ops.INDEX and u.src[0].without_after is buf
  def acc_index(u): return index(u,acc) and u.without_after.src[1].vmin == u.without_after.src[1].vmax == 0
  def acc_load(u): return u.op is Ops.LOAD and len(u.src) == 1 and acc_index(u.src[0])
  init, update, output = stores
  if not acc_index(init.src[0]) or init.src[1].vmin != 0 or init.src[1].vmax != 0 or not acc_index(update.src[0]): return None
  value = update.src[1]
  if value.op is not Ops.ADD: return None
  pair = next(((l,p) for l,p in (value.src,value.src[::-1]) if acc_load(l) and p.op is Ops.MUL),None)
  if pair is None or not acc_load(output.src[1]): return None
  if all(l.dtype == dtypes.float32 for l in loads) and set(pair[1].src) == set(loads): input_itemsize = 4
  elif all(l.dtype == dtypes.bfloat16 for l in loads) and all(
      p.op is Ops.CAST and p.dtype == dtypes.float32 and len(p.src) == 1 for p in pair[1].src) and set(p.src[0] for p in pair[1].src) == set(loads):
    input_itemsize = 2
  else: return None
  read = pair[0]
  if [u for u in uops if u.op is Ops.LOAD and u.src[0].addrspace == AddrSpace.REG] != [read,output.src[1]]: return None
  if any(len(l.src) != 1 or l.src[0].op is not Ops.INDEX or l.src[0].src[0] not in params for l in loads): return None
  if output.src[0].op is not Ops.INDEX or (c:=output.src[0].src[0]) not in params: return None
  if c.dtype != dtypes.float32: return None
  if c in (l.src[0].src[0] for l in loads): return None
  # Check the lexical loop structure, including accumulator reset and final store.
  stack, outers = [], []
  for u in uops:
    if u.op is Ops.RANGE: stack.append(u)
    if u is init: outers = stack.copy()
    if u is output or u is output.src[1]:
      if stack != outers: return None
    if (u is update or u is read) and stack != ranges: return None
    if u.op is Ops.END:
      if len(u.src) != 2 or not stack or stack.pop() is not u.src[1]: return None
  if stack or len(outers) not in (1,2) or ranges[:len(outers)] != outers or len(outers) == len(ranges): return None
  return outers,stores,loads,input_itemsize

def match_gemm(uops:list[UOp]):
  from tinygrad.renderer.xdna import affine_stride
  params = [u for u in uops if u.op is Ops.PARAM]
  ranges = [u for u in uops if u.op is Ops.RANGE]
  if len(params) != 3 or any(p.addrspace != AddrSpace.GLOBAL or p.dtype not in (dtypes.float32,dtypes.bfloat16) for p in params): return None
  if any(r.dtype != dtypes.int32 or r.src[0].vmin != r.src[0].vmax or not 1 < r.src[0].vmax < 2**31 for r in ranges): return None
  if (dot:=match_dot(uops,params,ranges)) is None: return None
  outers,stores,loads,input_itemsize = dot
  output = stores[-1]
  c = output.src[0].src[0]
  reds = ranges[len(outers):]
  red = reds[-1]
  bounds = {r:int(r.src[0].vmax) for r in ranges}
  def affine(idx):
    coeffs = {r:affine_stride(idx,r) for r in ranges}
    zero = idx.substitute({r:r.const_like(0) for r in ranges},walk=True).simplify()
    if zero.vmin != zero.vmax or zero.vmin < 0 or any(s < 0 for s in coeffs.values()): raise ValueError('non-affine GEMM index')
    return int(zero.vmin), coeffs
  try:
    cbase, cs = affine(output.src[0].src[1])
    for la,lb in itertools.permutations(loads):
      a,b = la.src[0].src[0],lb.src[0].src[0]
      if a is b: continue
      abase, ass = affine(la.src[0].src[1])
      bbase, bs = affine(lb.src[0].src[1])
      for mr,nr in ([(outers[0],outers[1]),(outers[1],outers[0])] if len(outers) == 2 else [(None,outers[0]),(outers[0],None)]):
        m,n,k = bounds[mr] if mr is not None else 1,bounds[nr] if nr is not None else 1,prod(bounds[r] for r in reds)
        if cbase or any(cs[r] for r in reds) or (mr is not None and cs[mr] != n) or (nr is not None and cs[nr] != 1): continue
        if (nr is not None and ass[nr]) or (mr is not None and bs[mr]): continue
        # These BF16 projections divide evenly into deep packets. Four rows
        # and 32 columns at K=192 fit the existing 16 KiB FIFO limit.
        tile_k = 192 if input_itemsize == 2 and n >= 32 and bounds[red] % 192 == 0 else 64
        meta = {'gemm':{'shape':[m,n,k], 'roles':[params.index(p) for p in (a,b,c)],
                        'strides':[[ass.get(mr,0),ass[red]],[bs[red],bs.get(nr,0)]], 'bases':[abase,bbase]},
                'params':[{'buffer_size':p.max_numel()*p.dtype.itemsize,'scalar':False,'write':p is c} for p in params],
                'size':gemm_layout((m,n,k),input_itemsize,tile_k)[-1], 'batch':MAX_GEMM_BATCH}
        if input_itemsize == 2: meta['gemm']['input_dtype'] = 'bfloat16'
        if len(reds) > 1: meta['gemm']['k_axes'] = [[bounds[r],ass[r],bs[r]] for r in reds]
        if tile_k != 64:
          meta['gemm']['tile_k'] = tile_k
          meta['output_size'] = gemm_output_size((m,n,k))
          # Each pair of complete 32-column blocks can accumulate independently.
          if n%64 == 0 and not getenv('XDNA_SINGLE_TILE',0): meta['gemm']['compute_tiles'] = 2
        validate_gemm(meta)
        return meta
  except (NotImplementedError,ValueError): return None
  return None

def bf16_native_guard_source(tn:int, tk:int) -> str:
  # BF16 exponent fields64..190 give unbiased exponents -63..63. Every
  # product therefore has an exact, finite, NORMAL float32 representation.
  # Native multiply flushes subnormal products and may change zero signs.
  return f'''static inline int tg_bf16_operand_ok(unsigned short word) {{
  unsigned int mag = word & 0x7fffu;
  return mag >= 0x{BF16_SAFE_MIN:04x}u && mag <= 0x{BF16_SAFE_MAX:04x}u;
}}
static inline int tg_bf16_native_ok(const unsigned short *a, const unsigned short *b, const unsigned int *header) {{
  if (header[1] != 32) return 0;
  for (unsigned int m=0; m<header[0]; m++)
    for (unsigned int k=0; k<header[2]; k++)
      if (!tg_bf16_operand_ok(a[m*{tk}+k])) return 0;
  for (unsigned int k=0; k<header[2]; k++)
    for (unsigned int n=0; n<header[1]; n++)
      if (!tg_bf16_operand_ok(b[k*{tn}+n])) return 0;
  return 1;
}}
'''

def bf16_vector_row(tn:int, tk:int) -> str:
  return f'''v32bfloat16 av = (v32bfloat16)broadcast_to_v32int16((short)a[m*{tk}+k]);
        v32accfloat product = mul_elem_32(av,bv);
        v32accfloat previous = (v32accfloat)*(const v32float*)(accumulator+m*{tn});
        *(v32float*)(accumulator+m*{tn}) = (v32float)add(previous,product);'''

def render_bf16_gemm(meta, native:bool) -> str:
  tm,tn,tk,aoff,boff,size = gemm_layout(meta['gemm']['shape'],2,meta['gemm'].get('tile_k',64))
  scalar = f'''for (unsigned int k=0; k<header[2]; k++)
    for (unsigned int m=0; m<header[0]; m++)
      for (unsigned int n=0; n<header[1]; n++)
        accumulator[m*{tn}+n] += tg_bf16(a[m*{tk}+k])*tg_bf16(b[k*{tn}+n]);'''
  # Guard every active operand before using native products. Scalar fallback
  # retains exceptional-value behavior and avoids partial-column vector reads.
  vector_row = bf16_vector_row(tn,tk)
  vector = f'''if (tg_bf16_native_ok(a,b,header)) {{
    for (unsigned int k=0; k<header[2]; k++) {{
      v32bfloat16 bv = *(const v32bfloat16*)(b+k*{tn});
      for (unsigned int m=0; m<header[0]; m++) {{
        {vector_row}
      }}
    }}
  }}'''
  # Rounding remainders can be zero. In deep tiles, check each K
  # slice independently so that one such row does not scalarize 192 slices.
  if meta['gemm'].get('tile_k') == 192:
    vector += f''' else if (header[1] == 32) {{
    for (unsigned int k=0; k<header[2]; k++) {{
      int safe_b = 1;
      for (unsigned int n=0; n<32; n++) {{
        if (!tg_bf16_operand_ok(b[k*{tn}+n])) {{ safe_b = 0; break; }}
      }}
      v32bfloat16 bv = *(const v32bfloat16*)(b+k*{tn});
      for (unsigned int m=0; m<header[0]; m++) {{
        if (safe_b && tg_bf16_operand_ok(a[m*{tk}+k])) {{
          {vector_row}
        }} else {{
          for (unsigned int n=0; n<32; n++) accumulator[m*{tn}+n] += tg_bf16(a[m*{tk}+k])*tg_bf16(b[k*{tn}+n]);
        }}
      }}
    }}
  }}'''
  vector += f''' else {{
    {scalar}
  }}'''
  native = native and tn == 32
  source = bf16_gemm_preamble(tn,tk,native)+f'''static float accumulator[{tm*tn}] __attribute__((aligned(64)));
extern "C" void tinygrad_kernel(const unsigned char *in, unsigned char *out) {{
  const unsigned int *header = (const unsigned int*)in;
  const unsigned short *a = (const unsigned short*)(in+{aoff}), *b = (const unsigned short*)(in+{boff});
  if (header[3]) for (int i=0; i<{tm*tn}; i++) accumulator[i]=0.0f;
  {vector if native else scalar}
  for (unsigned int i=0; i<{meta.get('output_size',size)}; i++) out[i]=0;
  for (unsigned int m=0; m<header[0]; m++)
    for (unsigned int n=0; n<header[1]; n++) ((float*)out)[m*{tn}+n]=accumulator[m*{tn}+n];
}}
'''
  return json.dumps({**meta,'source':source},sort_keys=True)

def bf16_gemm_preamble(tn:int, tk:int, native:bool) -> str:
  return ('#include <aie2pintrin.h>\n'+bf16_native_guard_source(tn,tk) if native else '')+'''static inline float tg_bf16(unsigned short bits) {
  union { unsigned int u; float f; } value = {(unsigned int)bits<<16};
  return value.f;
}
'''

def render_gemm(meta, native_bf16:bool=True) -> str:
  if gemm_input_itemsize(meta['gemm']) == 2: return render_bf16_gemm(meta,native_bf16)
  return render_fp32_gemm(meta,meta['gemm']['shape'])

def render_fp32_gemm(meta, shape) -> str:
  tm,tn,tk,aoff,boff,size = gemm_layout(shape)
  # Partial sums live on the NPU across submissions. Each output tile starts
  # with reset=1, including JIT replay and re-entry after context replacement.
  source = f'''static float accumulator[{tm*tn}] __attribute__((aligned(32)));
void tinygrad_kernel(const unsigned char *in, unsigned char *out) {{
  const unsigned int *header = (const unsigned int*)in;
  const float *a = (const float*)(in+{aoff}), *b = (const float*)(in+{boff});
  if (header[3]) for (int i=0; i<{tm*tn}; i++) accumulator[i]=0.0f;
  for (unsigned int k=0; k<header[2]; k++)
    for (unsigned int m=0; m<header[0]; m++)
      for (unsigned int n=0; n<header[1]; n++)
        accumulator[m*{tn}+n] += a[m*{tk}+k]*b[k*{tn}+n];
  for (unsigned int i=0; i<{meta.get('output_size',size)}; i++) out[i]=0;
  for (unsigned int m=0; m<header[0]; m++)
    for (unsigned int n=0; n<header[1]; n++) ((float*)out)[m*{tn}+n]=accumulator[m*{tn}+n];
}}
'''
  return json.dumps({**meta,'source':source},sort_keys=True)
