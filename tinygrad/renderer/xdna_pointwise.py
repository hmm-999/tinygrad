"""Stream one independent contiguous input directly to one output through the compute tiles."""
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import XDNA_POINTWISE, getenv
from tinygrad.renderer.xdna_gemm import MAX_GEMM_BATCH
from tinygrad.renderer.xdna_window import difference_bounds, normalize_index
from tinygrad.uop.ops import GroupOp, Ops, UOp

def validate_pointwise(meta:dict):
  from tinygrad.renderer.xdna import MAX_PACKET_BYTES
  if set(meta)!={'pointwise','params'}: raise ValueError('invalid XDNA pointwise metadata')
  g,params = meta['pointwise'],meta['params']
  if not isinstance(g,dict) or set(g)!={'trips','chunk','compute_tiles','roles'}: raise ValueError('invalid XDNA pointwise plan')
  n,chunk,cores,roles = (g[k] for k in ('trips','chunk','compute_tiles','roles'))
  if (any(type(v) is not int for v in (n,chunk,cores)) or not 0<chunk<=n<2**31 or cores not in (1,2) or
      n%chunk or n//chunk>MAX_GEMM_BATCH or (n//chunk)%cores): raise ValueError('invalid XDNA pointwise geometry')
  if (not isinstance(roles,list) or len(roles)!=2 or any(type(i) is not int for i in roles) or set(roles)!={0,1} or
      not isinstance(params,list) or len(params)!=2): raise ValueError('invalid XDNA pointwise operands')
  for i,p in enumerate(params):
    if (not isinstance(p,dict) or set(p)!={'buffer_size','offset','itemsize','scalar','write'} or p['scalar'] is not False or
        p['write'] is not (i==roles[1]) or any(type(p[k]) is not int for k in ('buffer_size','offset','itemsize'))):
      raise ValueError('invalid XDNA pointwise storage')
    size,start,item = p['buffer_size'],p['offset'],p['itemsize']
    if (item not in (1,2,4,8) or size%item or start%item or not 0<=start<start+n*item<=size<2**31 or
        chunk*item>MAX_PACKET_BYTES or chunk*item%64): raise ValueError('invalid XDNA pointwise storage bounds')

def match_pointwise(uops:list[UOp]):
  from tinygrad.renderer.xdna import MAX_PACKET_BYTES
  if not XDNA_POINTWISE: return None
  # TinyELF signatures sort by the original slot. The C renderer preserves the
  # linear UOp order, which need not place the first argument first.
  params = sorted((u for u in uops if u.op is Ops.PARAM),key=lambda p:p.arg.slot)
  if [p.arg.slot for p in params]!=[0,1] or any(p.addrspace!=AddrSpace.GLOBAL for p in params): return None
  ranges,loads,stores,ends = ([u for u in uops if u.op is op] for op in (Ops.RANGE,Ops.LOAD,Ops.STORE,Ops.END))
  if any(len(group)!=1 for group in (ranges,loads,stores,ends)): return None
  lane,load,store,end = ranges[0],loads[0],stores[0],ends[0]
  if (len(load.src)!=1 or len(store.src)!=2 or end.src!=(store,lane) or lane.dtype!=dtypes.int32 or
      lane.src[0].vmin!=lane.src[0].vmax or not 0<(n:=int(lane.src[0].vmax))<2**31): return None
  if not uops.index(lane)<uops.index(load)<uops.index(store)<uops.index(end): return None
  pure = GroupOp.ALU | {Ops.CAST,Ops.BITCAST,Ops.CONST}
  allowed = pure|{Ops.PARAM,Ops.INDEX,Ops.LOAD,Ops.STORE,Ops.RANGE,Ops.END,Ops.SINK}
  if any(u.op not in allowed for u in uops): return None
  # A core's range starts at zero for each FIFO object. Only the two proven
  # addresses may depend on the global lane. The stored arithmetic must not.
  value = store.src[1]
  if (load.max_numel()!=1 or value.max_numel()!=1 or load not in value.backward_slice_with_self or
      any(u.op not in pure for u in value.toposort(gate=lambda u:u is not load))): return None
  addrs = [load.src[0],store.src[0]]
  if any(a.op is not Ops.INDEX or len(a.src)!=2 or a.src[0] not in params or a.max_numel()!=1 or a.dtype!=a.src[0].dtype for a in addrs): return None
  if set(a.src[0] for a in addrs)!=set(params) or len([u for u in uops if u.op is Ops.INDEX])!=2: return None
  roles = [params.index(a.src[0]) for a in addrs]
  sizes = [p.dtype.itemsize for p in params]
  if n*sum(sizes)<=MAX_PACKET_BYTES: return None
  cores = 1 if getenv("XDNA_SINGLE_TILE",0) else 2
  chunk = next((n//count for count in range(cores,MAX_GEMM_BATCH+1,cores) if n%count==0 and
                all((n//count)*s<=MAX_PACKET_BYTES and ((n//count)*s)%64==0 for s in sizes)),None)
  if chunk is None: return None
  descs = []
  for i,p in enumerate(params):
    addr = addrs[roles.index(i)]
    try: lo,hi = difference_bounds(normalize_index(addr.src[1]),lane)
    except NotImplementedError: return None
    if lo!=hi or lo<0 or lo+n>p.max_numel(): return None
    descs.append({'buffer_size':p.max_numel()*sizes[i],'offset':lo*sizes[i],'itemsize':sizes[i],'scalar':False,'write':i==roles[1]})
  meta = {'pointwise':{'trips':n,'chunk':chunk,'compute_tiles':cores,'roles':roles},'params':descs}
  try: validate_pointwise(meta)
  except ValueError: return None
  return lane,meta
