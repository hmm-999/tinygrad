"""Bounded staging for nested independent loops and symbolic buffer offsets."""
import functools, itertools, math
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import XDNA_AFFINE_BATCH, ceildiv, getenv, prod, round_up
from tinygrad.uop.ops import Ops, UOp

MAX_WINDOW_BATCH = 16

def affine_batch_window(uops:list[UOp], tiling):
  """Reuse a proven single-lane affine layout when consecutive packets can run together."""
  axis,trips,chunk,windows = tiling
  if (not XDNA_AFFINE_BATCH or chunk>=trips or len(windows)>16 or sum(u.op is Ops.RANGE for u in uops)!=1 or
      any(u.op in (Ops.BUFFER,Ops.SPECIAL,Ops.BARRIER) for u in uops)): return None
  items = sorted(windows,key=lambda p:p.arg.slot)
  written = {u.src[0].buf_uop for u in uops if u.op is Ops.STORE}
  offset,params = round_up(4*(3+len(items)),64),[]
  for p in items:
    start,stride,span = windows[p]
    width,capacity = p.dtype.itemsize,p.max_numel()*p.dtype.itemsize
    if (p.addrspace!=AddrSpace.GLOBAL or stride!=width or span!=width or width not in (1,2,4,8) or
        start<0 or start%width or start+trips*width>capacity or capacity>=2**31): return None
    base = ['axis',0] if start==0 else ['add',['axis',0],start//width]
    params.append({'offset':offset,'size':chunk*width,'buffer_size':capacity,'scalar':False,'write':p in written,
                   'base':base,'itemsize':width,'step':1,'bounds':None})
    offset += round_up(chunk*width,64)
  if offset>16384: return None
  batch = min(MAX_WINDOW_BATCH,ceildiv(trips,chunk))
  window = {'axes':[trips],'chunk':chunk}
  if not getenv('XDNA_SINGLE_TILE',0):
    window['compute_tiles'] = 2
    batch = round_up(batch,2)  # Unused slots have active=0, including a partial final batch.
  meta = {'window':window,'params':params,'size':offset,'batch':batch}
  validate_window(meta)
  return [axis],items,meta

def normalize_index(index:UOp) -> UOp:
  """Cancel reshape divisions using RANGE bounds, including symbolic lengths."""
  original_ranges = {u.arg:u for u in index.toposort() if u.op is Ops.RANGE}
  if sum(u.op is Ops.RANGE for u in index.toposort()) != len(original_ranges):
    raise NotImplementedError('XDNA window needs unique declared loop identities')
  def factors(u): return factors(u.src[0])+factors(u.src[1]) if u.op is Ops.MUL else [u]
  def terms(u): return terms(u.src[0])+terms(u.src[1]) if u.op is Ops.ADD else [u]
  @functools.cache
  def rec(u):
    u = u.without_after
    if u.op in (Ops.PARAM,Ops.RANGE,Ops.CONST): return u
    v = u.replace(src=tuple(rec(s) for s in u.src))
    # Address proofs use mathematical integers, so reject arithmetic that could
    # wrap in the generated C before using distributivity or cancelling terms.
    bounds = None
    if v.op in (Ops.ADD,Ops.SUB,Ops.MUL):
      a,b = v.src
      values = [x+y if v.op is Ops.ADD else x-y if v.op is Ops.SUB else x*y
                for x,y in itertools.product((int(a.vmin),int(a.vmax)),(int(b.vmin),int(b.vmax)))]
      bounds = min(values),max(values)
    elif v.op is Ops.NEG: bounds = -int(v.src[0].vmax),-int(v.src[0].vmin)
    elif v.op is Ops.SHL:
      a,b = v.src
      if a.vmin < 0 or not 0 <= b.vmin <= b.vmax < 31: raise NotImplementedError('XDNA window needs nonnegative bounded shifts')
      bounds = int(a.vmin)<<int(b.vmin),int(a.vmax)<<int(b.vmax)
    if bounds and v.dtype in (dtypes.int32,dtypes.uint32,dtypes.int64,dtypes.uint64) and not v.dtype.min <= bounds[0] <= bounds[1] <= v.dtype.max:
      raise NotImplementedError('XDNA window address arithmetic can overflow')
    if v.op in (Ops.SHL,Ops.SHR) and v.src[0].vmin >= 0 and v.src[1].vmin == v.src[1].vmax:
      a,shift = v.src[0],int(v.src[1].vmin)
      if 0 <= shift < 31 and (v.op is Ops.SHR or int(a.vmax)*(1<<shift) < 2**31):
        v = a*(1<<shift) if v.op is Ops.SHL else a//(1<<shift)
    if v.op in (Ops.TRUNCDIV,Ops.TRUNCMOD) and v.src[0].vmin >= 0 and v.src[1].vmin > 0:
      v = v.replace(op=Ops.DIV if v.op is Ops.TRUNCDIV else Ops.MOD)
    if v.op is Ops.AND and v.src[0].vmin >= 0 and v.src[1].vmin == v.src[1].vmax:
      mask = int(v.src[1].vmin)
      if mask >= 0 and (mask+1)&mask == 0: v = v.src[0]%(mask+1)
    v = v.simplify()
    if v.op in (Ops.DIV,Ops.MOD) and v.src[0].vmin >= 0 and v.src[1].vmin > 0:
      a,denom = v.src
      if a.vmax < denom.vmin: return denom.const_like(0) if v.op is Ops.DIV else a
      quotient,remainder = denom.const_like(0),[]
      for term in terms(a):
        fs = factors(term)
        match = next(((i,int(f.vmin)//int(denom.vmin)) for i,f in enumerate(fs)
                      if int(f.vmin)%int(denom.vmin) == 0 and
                      difference_bounds(f,denom*(int(f.vmin)//int(denom.vmin))) == (0,0)),None)
        if match is not None:
          i,scale = match
          fs.pop(i)
          part = denom.const_like(scale)
          for f in fs: part = part*f
          quotient = quotient+part
        else: remainder.append(term)
      if not remainder: return quotient.simplify() if v.op is Ops.DIV else denom.const_like(0)
      if len(remainder) == 1 and (r:=remainder[0]).op is Ops.RANGE and difference_bounds(rec(r.src[0]),denom) == (0,0):
        return quotient.simplify() if v.op is Ops.DIV else r
    return v
  result = rec(index)
  # Simplifying an index can simplify AFTER dependencies in its RANGE leaves.
  # Restore the declared loop objects so subsequent coordinate substitution is exact.
  return result.substitute({u:original_ranges[u.arg] for u in result.toposort() if u.op is Ops.RANGE},walk=True)

def difference_bounds(a:UOp, b:UOp) -> tuple[int,int]:
  # Cancel shared address terms explicitly. Late SHL/address expressions are
  # not always distributed by the general symbolic simplifier.
  terms:dict[UOp,int] = {}
  def add(u, coefficient):
    u = u.without_after
    if u.op in (Ops.ADD,Ops.SUB):
      add(u.src[0],coefficient)
      add(u.src[1],coefficient if u.op is Ops.ADD else -coefficient)
    elif u.op is Ops.NEG: add(u.src[0],-coefficient)
    elif u.op is Ops.SHL and u.src[1].vmin == u.src[1].vmax: add(u.src[0],coefficient*(1 << int(u.src[1].vmin)))
    elif u.op is Ops.MUL and any(s.vmin == s.vmax for s in u.src):
      fixed,other = u.src if u.src[0].vmin == u.src[0].vmax else u.src[::-1]
      add(other,coefficient*int(fixed.vmin))
    else: terms[u] = terms.get(u,0)+coefficient
  add(a,1)
  add(b,-1)
  return (sum(min(c*int(u.vmin),c*int(u.vmax)) for u,c in terms.items()),
          sum(max(c*int(u.vmin),c*int(u.vmax)) for u,c in terms.items()))

def row_address(index:UOp, row:UOp, lane:UOp) -> tuple[int,int]:
  from tinygrad.renderer.xdna import affine_stride
  stride = affine_stride(index,row)
  lo,hi = difference_bounds(index,row*stride+lane)
  if lo != hi: raise NotImplementedError('XDNA row segment needs a unit lane stride and constant offset')
  return stride,lo

def row_segments(accesses:list[UOp], indices:dict[UOp,UOp], users:dict[UOp,list[UOp]],
                 row:UOp, lane:UOp, width:int) -> tuple[int,list[list[int]]]|None:
  spans:dict[int,tuple[int,int]] = {}
  strides = set()
  for a in accesses:
    try: stride,bias = row_address(indices[a],row,lane)
    except NotImplementedError: return None
    strides.add(stride)
    loads = users.get(a,[])
    if not loads or any(u.op is not Ops.LOAD or u.src[0] is not a or len(u.src) not in (1,3) for u in loads): return None
    for load in loads:
      lo,hi = 0,width
      if len(load.src)==3:
        for term in load.src[2].split_uop(Ops.AND):
          if term.op is not Ops.CMPLT: continue
          a0,a1 = term.src
          if a0 is lane: hi = min(hi,int(a1.vmax))
          if a1 is lane: lo = max(lo,int(a0.vmin)+1)
      if lo>=hi: return None
      prev = spans.get(bias,(lo,hi))
      spans[bias] = min(prev[0],lo),max(prev[1],hi)
  segments = [[bias,lo,hi] for bias,(lo,hi) in sorted(spans.items())]
  if len(strides)!=1 or len(segments)<2 or any(b+h>=c+l for (b,_,h),(c,l,_) in zip(segments,segments[1:])): return None
  stride = strides.pop()
  start,end = sorted((0,stride*(int(row.src[0].vmax)-1)))
  if start+segments[0][0]+segments[0][1]<0 or end+segments[-1][0]+segments[-1][2]>accesses[0].src[0].max_numel(): return None
  return stride,segments

def expression(u:UOp, refs:dict[UOp,list]):
  u = u.without_after
  if u in refs: return refs[u]
  if u.op is Ops.CONST and type(u.arg) is int: return u.arg
  if u.op is Ops.CAST and u.dtype.min <= u.src[0].vmin <= u.src[0].vmax <= u.dtype.max: return expression(u.src[0],refs)
  names = {Ops.ADD:'add',Ops.SUB:'sub',Ops.MUL:'mul',Ops.SHL:'shl',Ops.SHR:'shr',Ops.DIV:'div',Ops.MOD:'mod',
           Ops.TRUNCDIV:'div',Ops.TRUNCMOD:'mod',Ops.MAX:'max'}
  if u.op not in names: raise NotImplementedError('XDNA window offset is not bounded integer address arithmetic')
  if u.op in (Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD) and (u.src[0].vmin < 0 or u.src[1].vmin <= 0):
    raise NotImplementedError('XDNA window division requires nonnegative operands')
  return [names[u.op],*(expression(s,refs) for s in u.src)]

def evaluate(expr, args, coords):
  if type(expr) is int: return expr
  op = expr[0]
  if op == 'arg': return args[expr[1]]
  if op == 'axis': return coords[expr[1]]
  a,b = (evaluate(s,args,coords) for s in expr[1:])
  return {'add':lambda:a+b,'sub':lambda:a-b,'mul':lambda:a*b,'shl':lambda:a<<b,'shr':lambda:a>>b,
          'div':lambda:a//b,'mod':lambda:a%b,'max':lambda:max(a,b)}[op]()

def expression_bounds(expr, args, axes, depth=0):
  if depth > 32: raise ValueError('XDNA window expression is too deep')
  if type(expr) is int:
    if not -2**31 <= expr < 2**31: raise ValueError('XDNA window constant out of range')
    return expr,expr
  if not isinstance(expr,list) or not expr: raise ValueError('invalid XDNA window expression')
  if expr[0] in ('arg','axis'):
    refs = args if expr[0] == 'arg' else axes
    if len(expr) != 2 or type(expr[1]) is not int or not 0 <= expr[1] < len(refs) or refs[expr[1]] is None:
      raise ValueError('invalid XDNA window reference')
    return refs[expr[1]]
  if len(expr) != 3 or expr[0] not in ('add','sub','mul','shl','shr','div','mod','max'): raise ValueError('invalid XDNA window operation')
  a,b = (expression_bounds(s,args,axes,depth+1) for s in expr[1:])
  op = expr[0]
  if op in ('div','mod') and (a[0] < 0 or b[0] <= 0): raise ValueError('invalid XDNA window divisor')
  if op in ('shl','shr') and (a[0] < 0 or not 0 <= b[0] <= b[1] < 31): raise ValueError('invalid XDNA window shift')
  if op == 'mod': bounds = (0,b[1]-1)
  else:
    vals = [evaluate([op,x,y],(),()) for x,y in itertools.product(a,b)]
    bounds = min(vals),max(vals)
  if not -2**31 <= bounds[0] <= bounds[1] < 2**31: raise ValueError('XDNA window expression can overflow')
  return bounds

def validate_window(meta):
  if set(meta) != {'window','params','size','batch'}: raise ValueError('invalid XDNA window metadata')
  if type(meta['batch']) is not int or not 1 <= meta['batch'] <= MAX_WINDOW_BATCH: raise ValueError('invalid XDNA window batch size')
  w,params = meta['window'],meta['params']
  if not isinstance(w,dict) or set(w)-{'compute_tiles'} != {'axes','chunk'}: raise ValueError('invalid XDNA window plan')
  if not isinstance(w['axes'],list) or len(w['axes']) > 8: raise ValueError('invalid XDNA window axes')
  if type(w['chunk']) is not int or w['chunk'] < 1: raise ValueError('invalid XDNA window chunk')
  if not isinstance(params,list) or not 1 <= len(params) <= 16: raise ValueError('invalid XDNA window parameters')
  if type(meta['size']) is not int or not 0 < meta['size'] <= 16384 or meta['size']%64: raise ValueError('invalid XDNA window packet')
  # An explicit active word follows coords, ends and parameter bases. It makes
  # padded packets no-ops even when this plan has no selected outer loops.
  end,args = round_up(4*(2*len(w['axes'])+len(params)+1),64),[]
  for p in params:
    if (not isinstance(p,dict) or ('planes' in p and 'segments' in p) or
        set(p)-{'planes','segments'} != {'offset','size','buffer_size','scalar','write','base','itemsize','step','bounds'}):
      raise ValueError('invalid XDNA window parameter')
    if any(type(p[k]) is not int for k in ('offset','size','buffer_size','itemsize','step')): raise ValueError('invalid XDNA window storage')
    if (p['itemsize'] not in (1,2,4,8) or p['offset'] < end or p['offset']%64 or p['size'] <= 0 or
        p['size']%p['itemsize'] or not 0 < p['buffer_size'] < 2**31 or p['buffer_size']%p['itemsize'] or
        not 0 < p['step'] < 2**31 or (p['size']//p['itemsize']-1)*p['step'] >= 2**31 or
        p['offset']+p['size'] > meta['size']): raise ValueError('invalid XDNA window storage bounds')
    if type(p['scalar']) is not bool or type(p['write']) is not bool: raise ValueError('invalid XDNA window flags')
    if 'planes' in p:
      planes = p['planes']
      if (p['write'] or p['scalar'] or p['step'] != 1 or p['base'] != ['axis',0] or
          len(w['axes']) != 1 or type(width:=w['axes'][0]) is not int or width <= 0 or
          not isinstance(planes,list) or len(planes) < 2 or any(type(base) is not int for base in planes) or
          planes[0] < 0 or any(a+width>b for a,b in zip(planes,planes[1:])) or (planes[-1]+width)*p['itemsize']>p['buffer_size'] or
          p['size'] != len(planes)*w['chunk']*p['itemsize']): raise ValueError('invalid XDNA read-only window planes')
    if p['scalar']:
      if (p['write'] or p['base'] != 0 or p['step'] != 1 or p['itemsize'] != 4 or p['size'] != 4 or p['buffer_size'] != 4 or
          not isinstance(p['bounds'],list) or len(p['bounds']) != 2 or any(type(v) is not int for v in p['bounds']) or
          not -2**31 <= p['bounds'][0] <= p['bounds'][1] < 2**31): raise ValueError('invalid XDNA window scalar')
    elif p['bounds'] is not None: raise ValueError('invalid XDNA buffer scalar bounds')
    args.append(p['bounds'])
    end = p['offset']+p['size']
  axes:list[tuple[int,int]] = []
  for expr in w['axes']:
    lo,hi = expression_bounds(expr,args,axes)
    if lo < 0 or hi < 1: raise ValueError('invalid XDNA loop bound')
    axes.append((0,hi-1))
  if w['chunk'] > (axes[-1][1]+1 if axes else 1): raise ValueError('invalid XDNA chunk bound')
  for p in params:
    if 'segments' not in p:
      expression_bounds(p['base'],args,axes)
      continue
    spans = p['segments']
    if (p['write'] or p['scalar'] or p['step']!=1 or len(axes)!=2 or type(width:=w['axes'][1]) is not int or w['chunk']!=width or
        not isinstance(spans,list) or len(spans)<2 or any(not isinstance(s,list) or len(s)!=3 or any(type(v) is not int for v in s) for s in spans)):
      raise ValueError('invalid XDNA read-only row segments')
    start,end = expression_bounds(p['base'],args,axes[:1])
    if (any(not 0<=lo<hi<=width or start+b+lo<0 or (end+b+hi)*p['itemsize']>p['buffer_size'] for b,lo,hi in spans) or
        any(b>=c or b+h>=c+l for (b,_,h),(c,l,_) in zip(spans,spans[1:])) or p['size']!=sum(hi-lo for _,lo,hi in spans)*p['itemsize']):
      raise ValueError('invalid XDNA read-only row segment bounds')
  if 'compute_tiles' in w:
    segmented = meta['batch']==MAX_WINDOW_BATCH and any('segments' in p for p in params)
    def stream(p):
      base = p['base']
      if base==['axis',0]: start = 0
      elif isinstance(base,list) and len(base)==3 and base[:2]==['add',['axis',0]] and type(base[2]) is int: start = base[2]
      else: return False
      return (p['step']==1 and not p['scalar'] and p['size']==w['chunk']*p['itemsize'] and start>=0 and
              (start+w['axes'][0])*p['itemsize']<=p['buffer_size'])
    streamed = len(axes)==1 and type(w['axes'][0]) is int and all(stream(p) for p in params)
    if type(w['compute_tiles']) is not int or w['compute_tiles']!=2 or meta['batch']%2 or not (segmented or streamed):
      raise ValueError('invalid XDNA window compute tiles')

def window_steps(meta, args):
  for arg,p in zip(args,meta['params']):
    if p['scalar'] and (type(arg) is not int or not p['bounds'][0] <= arg <= p['bounds'][1]):
      raise ValueError('XDNA scalar outside compiled window bounds')
  axes,chunk = meta['window']['axes'],meta['window']['chunk']
  def walk(coords,ends):
    if len(coords) == len(axes):
      yield coords,ends,[evaluate(p['base'],args,coords) for p in meta['params']]
      return
    n = evaluate(axes[len(coords)],args,coords)
    step = chunk if len(coords)+1 == len(axes) else 1
    for start in range(0,n,step): yield from walk(coords+[start],ends+[min(start+step,n)])
  yield from walk([],[])

def window_plan(uops:list[UOp]):
  from tinygrad.renderer.xdna import affine_stride
  params,ranges = sorted((u for u in uops if u.op is Ops.PARAM),key=lambda p:p.arg.slot),[u for u in uops if u.op is Ops.RANGE]
  if not params or len(params) > 16: raise NotImplementedError('XDNA window tiling needs bounded parameters')
  if any(r.dtype != dtypes.int32 or not 0 <= r.src[0].vmin <= r.src[0].vmax < 2**31 for r in ranges):
    raise NotImplementedError('XDNA window loops must have nonnegative int32 bounds')
  if any(u.op in (Ops.CALL,Ops.BACKEDGE,Ops.SPECIAL,Ops.BARRIER) for u in uops): raise NotImplementedError('unsupported XDNA window control flow')
  if any(p.addrspace == AddrSpace.ALU and p.dtype != dtypes.int32 for p in params): raise NotImplementedError('XDNA window scalars must be int32')
  accesses = {p:[u for u in uops if u.op is Ops.INDEX and u.src[0] is p] for p in params}
  if any(a.max_numel() != 1 for aa in accesses.values() for a in aa): raise NotImplementedError('XDNA dynamic windows require scalar accesses')
  indices = {a:normalize_index(a.src[1]) for aa in accesses.values() for a in aa}
  written = {u.src[0].buf_uop for u in uops if u.op is Ops.STORE}
  if any(u.op is Ops.INDEX and u.addrspace == AddrSpace.GLOBAL and u.src[0] not in params for u in uops):
    raise NotImplementedError('XDNA window needs direct parameter accesses')
  for count in range(min(len(ranges),8)+1):
    chosen = ranges[:count]
    if any(r.dtype != dtypes.int32 or not 0 <= r.src[0].vmin <= r.src[0].vmax < 2**31 or r.src[0].vmax < 1 for r in chosen): continue
    # A selected prefix must be a single nested loop chain containing every
    # global store. Register accumulators must reset before any read per tile.
    active,entered,valid = not count,not count,True
    controls,initialized = [],set()
    outer = {u for u in uops[:uops.index(chosen[-1])] if u.op is Ops.BUFFER} if count else set()
    for u in uops:
      if u.op in (Ops.RANGE,Ops.IF): controls.append(u)
      if count and u is chosen[-1]:
        active,entered = True,True
        if controls != chosen: valid = False
      if u.op in (Ops.LOAD,Ops.STORE) and u.src[0].buf_uop in outer:
        buf = u.src[0].buf_uop
        if (u.op is Ops.STORE and active and all(c.op is Ops.RANGE and c.src[0].vmin > 0 for c in controls) and
            buf.max_numel() == 1 and u.src[0].dtype == buf.dtype and
            u.src[0].op is Ops.INDEX and u.src[0].src[1].vmin == u.src[0].src[1].vmax == 0): initialized.add(buf)
        if buf not in initialized: valid = False
      if u.op is Ops.STORE and u.src[0].addrspace == AddrSpace.GLOBAL and not active: valid = False
      if entered and not active and u.op in (Ops.RANGE,Ops.IF): valid = False
      if u.op in (Ops.END,Ops.ENDIF):
        if not controls:
          valid = False
          break
        if u.op is Ops.END and (len(u.src) != 2 or controls[-1] is not u.src[1]): valid = False
        if u.op is Ops.ENDIF and controls[-1].op is not Ops.IF: valid = False
        ended = controls.pop()
        if count and ended is chosen[-1]: active = False
    if not valid or controls: continue
    aliases = {r:UOp.variable(f'xdna_axis_{i}',0,int(r.src[0].vmax)-1,dtypes.int32) for i,r in enumerate(chosen)}
    # Plain proof variables keep scheduling dependencies from changing the
    # identity of inner RANGE nodes when outer coordinates are substituted.
    residuals = {r:UOp.variable(f'xdna_residual_{i}',0,max(0,int(r.src[0].vmax)-1),dtypes.int32) for i,r in enumerate(ranges[count:])}
    refs = {p:['arg',i] for i,p in enumerate(params) if p.addrspace == AddrSpace.ALU} | {aliases[r]:['axis',i] for i,r in enumerate(chosen)}
    try:
      axis_exprs = [expression(r.src[0].without_after.substitute(aliases,walk=True).simplify(),refs) for r in chosen]
      # A single pointwise loop can read several disjoint planes of a tensor.
      # Prove each access is lane+constant and each complete plane fits its input.
      # Only the active lanes of each plane need to travel in the packet.
      planes = {}
      if len(ranges)==count==1 and type(width:=axis_exprs[0]) is int:
        for p in params:
          if p in written or p.addrspace != AddrSpace.GLOBAL or len(accesses[p]) < 2: continue
          bounds = [difference_bounds(indices[a],chosen[0]) for a in accesses[p]]
          offsets = sorted({a for a,_ in bounds})
          if (len(offsets)>1 and all(a==b for a,b in bounds) and offsets[0]>=0 and offsets[-1]+width<=p.max_numel() and
              all(a+width<=b for a,b in zip(offsets,offsets[1:]))): planes[p] = offsets
      # A whole row can read disjoint source runs at row*stride+bias+lane.
      # Only direct LOAD predicates constrain lanes. All uses of an address
      # must be covered, including any unguarded use of the same address.
      segments = {}
      if len(ranges)==count==2 and type(width:=axis_exprs[1]) is int:
        users:dict[UOp,list[UOp]] = {}
        for u in uops:
          for s in u.src:
            if s.op is Ops.INDEX: users.setdefault(s,[]).append(u)
        for p in params:
          if p not in written and p.addrspace==AddrSpace.GLOBAL and len(accesses[p])>1:
            if (runs:=row_segments(accesses[p],indices,users,chosen[0],chosen[1],width)) is not None: segments[p] = runs
      def plan(chunk):
        shift = UOp.variable('xdna_lane',0,chunk-1,dtypes.int32) if chunk > 1 else UOp.const(0,dtypes.int32)
        at_tile = aliases | residuals | ({chosen[-1]:aliases[chosen[-1]]+shift} if count else {})
        at_base = aliases | {r:r.const_like(0) for r in ranges[count:]}
        result,offset = [],round_up(4*(2*count+len(params)+1),64)
        for p in params:
          scalar,itemsize = p.addrspace == AddrSpace.ALU,p.dtype.itemsize
          base,size,step = UOp.const(0,dtypes.int32),p.max_numel()*itemsize,1
          if p in planes: base,size = aliases[chosen[0]],len(planes[p])*chunk*itemsize
          elif p in segments:
            stride,runs = segments[p]
            base,size = (aliases[chosen[0]]*stride).simplify(),sum(hi-lo for _,lo,hi in runs)*itemsize
          elif not scalar and accesses[p]:
            base = indices[accesses[p][0]].substitute(at_base,walk=True).simplify()
            tile_indices = [indices[a].substitute(at_tile,walk=True).simplify() for a in accesses[p]]
            diffs = [difference_bounds(index,base) for index in tile_indices]
            lo = min(d[0] for d in diffs)
            hi = max(d[1]+a.max_numel() for d,a in zip(diffs,accesses[p]))
            if hi-lo > 2**31: raise NotImplementedError('XDNA window index difference can overflow')
            # Compress gaps only when all residual accesses are affine with
            # constant strides and constant offsets from the same window base.
            varying = list(residuals.values())+([shift] if chunk > 1 else [])
            try:
              coefficients = [affine_stride(index,r) for index in tile_indices for r in varying]
              offsets = [difference_bounds(index.substitute({r:r.const_like(0) for r in varying},walk=True).simplify(),base)
                         for index in tile_indices]
              if all(a == b for a,b in offsets): step = math.gcd(*coefficients,*(a for a,_ in offsets)) or 1
            except NotImplementedError: pass
            if lo%step: step = 1
            base,size = (base+lo).simplify(),((hi-lo-1)//step+1)*itemsize
          offset = round_up(offset,64)
          result.append({'offset':offset,'size':size,'buffer_size':p.max_numel()*itemsize,'scalar':scalar,
                         'write':p in written,'base':expression(base,refs),**({'planes':planes[p]} if p in planes else {}),
                         **({'segments':segments[p][1]} if p in segments else {}),
                         'itemsize':itemsize,'step':step,'bounds':[int(p.vmin),int(p.vmax)] if scalar else None})
          offset += size
        return {'window':{'axes':axis_exprs,'chunk':chunk},'params':result,'size':round_up(offset,64),'batch':MAX_WINDOW_BATCH}
      if segments:
        try:
          meta = plan(axis_exprs[1])
          meta['batch'] = min(MAX_WINDOW_BATCH,int(chosen[0].src[0].vmax))
          if meta['batch']==MAX_WINDOW_BATCH and not getenv('XDNA_SINGLE_TILE',0): meta['window']['compute_tiles'] = 2
          validate_window(meta)
          return chosen,params,meta
        except (NotImplementedError,ValueError): segments.clear()
      meta = plan(1)
      if meta['size'] > 16384: continue
      lo,hi = 1,int(chosen[-1].src[0].vmax) if count else 1
      while lo < hi:
        mid = (lo+hi+1)//2
        if plan(mid)['size'] <= 16384: lo = mid
        else: hi = mid-1
      meta = plan(lo)
      windows = prod(int(r.src[0].vmax) for r in chosen[:-1])*ceildiv(int(chosen[-1].src[0].vmax),lo) if chosen else 1
      meta['batch'] = min(MAX_WINDOW_BATCH,windows)
      validate_window(meta)
      return chosen,params,meta
    except (NotImplementedError,ValueError): continue
  raise NotImplementedError('XDNA kernel needs tiling beyond bounded independent loop windows')
