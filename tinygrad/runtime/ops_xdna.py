from __future__ import annotations
import ctypes, json, os, pathlib, struct, time
from contextlib import ExitStack
from typing import Literal
from tinygrad.device import Compiled, Program, HostAllocator, BufferStorage, BufferSpec, MMIOInterface
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ContextVar, ceildiv, prod, unwrap, getenv
from tinygrad.renderer import TinyELF
from tinygrad.renderer.xdna import XDNARenderer, MAX_PACKET_BYTES
from tinygrad.renderer.xdna_delta import validate_delta
from tinygrad.renderer.xdna_gemm import MAX_GEMM_BATCH, gemm_input_itemsize, gemm_layout, reduction_axes, reduction_tiles, validate_gemm
from tinygrad.renderer.xdna_gather import gather_layout, validate_gather
from tinygrad.renderer.xdna_matvec import validate_matvec
from tinygrad.renderer.xdna_pointwise import validate_pointwise
from tinygrad.renderer.xdna_q4k import validate_q4k
from tinygrad.renderer.xdna_q8 import validate_q8
from tinygrad.renderer.xdna_window import evaluate, validate_window, window_steps
from tinygrad.runtime.support.xdna import XDNA, XDNABuffer
from tinygrad.uop.ops import to_max_shape

XDNA_BF16_PANELS = ContextVar('XDNA_BF16_PANELS',1)

def unpack_kernel(lib:bytes):
  if len(lib) < 17 or lib[:5] != b'XDNA\x01': raise ValueError("invalid XDNA executable")
  nm, np, ni = struct.unpack_from('<III', lib, 5)
  if not nm or not np or not ni or ni%4 or 17+nm+np+ni != len(lib): raise ValueError("invalid XDNA executable lengths")
  meta = json.loads(lib[17:17+nm])
  if isinstance(meta,dict) and 'pointwise' in meta:
    validate_pointwise(meta)
    return meta, lib[17+nm:17+nm+np], lib[17+nm+np:]
  if isinstance(meta,dict) and 'gated_delta' in meta:
    validate_delta(meta)
    return meta, lib[17+nm:17+nm+np], lib[17+nm+np:]
  if isinstance(meta,dict) and ('q4k_gemv' in meta or 'q8_gemv' in meta):
    (validate_q4k if 'q4k_gemv' in meta else validate_q8)(meta)
    return meta, lib[17+nm:17+nm+np], lib[17+nm+np:]
  if isinstance(meta,dict) and 'matvec' in meta:
    validate_matvec(meta)
    return meta, lib[17+nm:17+nm+np], lib[17+nm+np:]
  if isinstance(meta,dict) and 'window' in meta:
    validate_window(meta)
    return meta, lib[17+nm:17+nm+np], lib[17+nm+np:]
  if isinstance(meta,dict) and 'gather' in meta:
    validate_gather(meta)
    return meta, lib[17+nm:17+nm+np], lib[17+nm+np:]
  if isinstance(meta,dict) and 'gemm' in meta:
    validate_gemm(meta)
    return meta, lib[17+nm:17+nm+np], lib[17+nm+np:]
  if not isinstance(meta, dict) or set(meta) != {'size', 'params', 'tiles', 'tiled'}: raise ValueError("invalid XDNA metadata")
  if type(meta['size']) is not int or not 0 < meta['size'] <= MAX_PACKET_BYTES or meta['size']%64: raise ValueError("invalid packet size")
  if (type(meta['tiled']) is not bool or not isinstance(meta['tiles'], list) or len(meta['tiles']) != 2 or
      any(type(x) is not int or not 0 < x < 2**31 for x in meta['tiles']) or meta['tiles'][1] > meta['tiles'][0] or
      (not meta['tiled'] and meta['tiles'] != [1, 1])): raise ValueError("invalid XDNA tile bounds")
  if not isinstance(meta['params'], list) or not meta['params']: raise ValueError("missing XDNA parameters")
  end = 64 if meta['tiled'] else 0
  for p in meta['params']:
    if not isinstance(p, dict) or set(p) != {'offset', 'size', 'scalar', 'write', 'buffer_size', 'base', 'stride'}:
      raise ValueError("invalid XDNA parameter metadata")
    if any(type(p[k]) is not int for k in ('offset', 'size', 'buffer_size', 'base', 'stride')): raise ValueError("invalid argument integer")
    if (p['size'] <= 0 or p['offset'] < end or p['offset']%64 or p['offset']+p['size'] > meta['size'] or
        p['buffer_size'] <= 0 or p['stride'] < 0): raise ValueError("invalid argument bounds")
    if type(p['scalar']) is not bool or type(p['write']) is not bool or (p['scalar'] and p['write']): raise ValueError("invalid argument flags")
    if p['scalar'] and (p['size'] != p['buffer_size'] or p['base'] or p['stride']): raise ValueError("invalid scalar storage")
    if not meta['tiled'] and (p['base'] or p['stride'] or p['buffer_size'] != p['size']): raise ValueError("invalid untiled argument")
    end = p['offset']+p['size']
  return meta, lib[17+nm:17+nm+np], lib[17+nm+np:]

class XDNAProgram(Program['XDNADevice']):
  def __init__(self, dev:XDNADevice, obj:TinyELF, links=None):
    if links: raise NotImplementedError("XDNA external kernel linking is not supported")
    self.dev, self.signature, self.name = dev, obj.signature, obj.name
    self.meta, self.pdi, self.instructions = unpack_kernel(obj.lib)
    if len(self.signature) != len(self.meta['params']): raise ValueError("XDNA signature mismatch")
    for (_, space, dtype, shape), p in zip(self.signature, self.meta['params']):
      if (space == AddrSpace.ALU) != p['scalar'] or prod(to_max_shape(shape))*dtype.itemsize != p['buffer_size']:
        raise ValueError("XDNA argument storage does not match its signature")
      if 'window' in self.meta and p['itemsize'] != dtype.itemsize: raise ValueError('XDNA window element size does not match its signature')
      if 'pointwise' in self.meta and (space != AddrSpace.GLOBAL or p['itemsize'] != dtype.itemsize):
        raise ValueError('XDNA pointwise operand does not match its signature')
      if 'matvec' in self.meta and (dtype != (dtypes.int32 if p['scalar'] else dtypes.float32) or
                                    space != (AddrSpace.ALU if p['scalar'] else AddrSpace.GLOBAL)):
        raise ValueError('XDNA matvec operand does not match its signature')
    if 'gemm' in self.meta:
      g = self.meta['gemm']
      input_dtype = dtypes.bfloat16 if gemm_input_itemsize(g) == 2 else dtypes.float32
      if any(self.signature[role][2] != dtype for role,dtype in zip(g['roles'],(input_dtype,input_dtype,dtypes.float32))):
        raise ValueError('XDNA GEMM dtypes do not match its signature')
      if self.meta.get('direct_gemm') and any(space != AddrSpace.GLOBAL for _,space,_,_ in self.signature):
        raise ValueError('XDNA direct GEMM requires global operands')
    if ('q4k_gemv' in self.meta or 'q8_gemv' in self.meta) and any(space != AddrSpace.GLOBAL or dtype != dt for (_,space,dtype,_),dt in
                                      zip(self.signature,(dtypes.float32,dtypes.float32,dtypes.uint8))):
      raise ValueError("XDNA packed GEMV requires global FP32 output, FP32 activation and packed uint8 weights")
    if 'gated_delta' in self.meta and any(space != AddrSpace.GLOBAL or dtype != dtypes.float32 for _,space,dtype,_ in self.signature):
      raise ValueError("XDNA gated delta requires global FP32 buffers")

  def __call__(self, *args, global_size=(1,1,1), local_size=(1,1,1), wait=False, timeout=None):
    if global_size != (1,1,1) or local_size != (1,1,1): raise ValueError("XDNA uses a compile-time tile layout")
    if len(args) != len(self.signature): raise ValueError("XDNA argument count mismatch")
    self.dev.raw.check_open()
    with self.dev.raw.lock:
      self.dev.raw.load(self.pdi, self.instructions)
      inp, out = self.dev.packet_in, self.dev.packet_out
      params = self.meta['params']
      # Output writes can begin while another view of the same bytes is still in use.
      for i, (a, p) in enumerate(zip(args, params)):
        if p['scalar']: continue
        for b, q in zip(args[i+1:], params[i+1:]):
          if q['scalar'] or not (p['write'] or q['write']): continue
          x,y = (a.offset,b.offset) if isinstance(a,XDNAPointer) and isinstance(b,XDNAPointer) and a.bo is b.bo else (a,b)
          sx,sy = p['buffer_size'],q['buffer_size']
          if pw:=self.meta.get('pointwise'):
            x,y,sx,sy = x+p['offset'],y+q['offset'],pw['trips']*p['itemsize'],pw['trips']*q['itemsize']
          if max(x,y) < min(x+sx,y+sy): raise ValueError("XDNA overlapping writable parameter views are unsupported")
      if self.meta.get('direct_gemm') or self.meta.keys() & {'q4k_gemv','q8_gemv','gated_delta','pointwise'}: return self._direct(args,wait,timeout)
      if 'gemm' in self.meta or 'matvec' in self.meta: return self._gemm(args,wait,timeout)
      if 'gather' in self.meta: return self._gather(args,wait,timeout)
      if 'window' in self.meta: return self._window(args,wait,timeout)
      trips, chunk = self.meta['tiles']
      elapsed = 0.0
      for tile_start in range(0, trips, chunk):
        packet = bytearray(self.meta['size'])
        if self.meta['tiled']: struct.pack_into('<ii', packet, 0, tile_start, min(tile_start+chunk, trips))
        transfers = []
        for arg, (_, space, dtype, _), p in zip(args, self.signature, params):
          if (space == AddrSpace.ALU) != p['scalar']: raise ValueError("XDNA argument type mismatch")
          if p['scalar']: struct.pack_into('<'+unwrap(dtype.fmt), packet, p['offset'], arg)
          else:
            begin = p['base']+p['stride']*tile_start
            lo, hi = max(0, begin), min(p['buffer_size'], begin+p['size'])
            if hi <= lo: continue
            offset, size = p['offset']+lo-begin, hi-lo
            packet[offset:offset+size] = ctypes.string_at(arg+lo, size)
            if p['write']: transfers.append((arg+lo, offset, size))
        inp.write(packet)
        # Poison output so a stale or missing DMA write fails numeric validation.
        out.write(b'\xa5'*len(packet))
        start = time.perf_counter()
        self.dev.raw.run([inp, out], timeout_ms=10000 if timeout is None else timeout)
        elapsed += time.perf_counter()-start
        result = out.read(len(packet))
        for address, offset, size in transfers: ctypes.memmove(address, result[offset:offset+size], size)
      return elapsed if wait else None

  def _direct(self,args,wait,timeout):
    with ExitStack() as temps:
      bos,views,copy_out = [],[],[]
      roles:tuple[int,...]|list[int]
      pointwise = self.meta.get('pointwise')
      inplace = 'gated_delta' in self.meta and self.meta.get('inplace',False)
      if pointwise: roles = pointwise['roles']
      elif 'gated_delta' in self.meta: roles = (2,0,1) if inplace else (2,3,0,1)
      elif 'q4k_gemv' in self.meta or 'q8_gemv' in self.meta: roles = (1,2,0)
      else: roles = self.meta['gemm']['roles']
      for role in roles:
        addr,p = args[role],self.meta['params'][role]
        offset,size = (p['offset'],pointwise['trips']*p['itemsize']) if pointwise else (0,p['buffer_size'])
        if isinstance(addr,XDNAPointer):
          if addr.bo.device is not self.dev.raw or not addr.bo.handle or p['buffer_size'] > addr.nbytes:
            raise ValueError('invalid XDNA direct buffer view')
          if (addr.bo.address+addr.offset+offset)%4 == 0:
            bos.append(addr.bo)
            views.append((addr.offset+offset,size))
            continue
        # Imported host storage and halfword-aligned views need an aligned driver BO.
        # Copy fresh input bytes on every invocation, including replay.
        storage = self.dev.allocator.alloc(size)
        temps.callback(self.dev.allocator.free,storage,size)
        if p['write']: copy_out.append((addr+offset,storage.buf,size))
        if not p['write'] or (inplace and role==0): ctypes.memmove(storage.buf,addr+offset,size)
        bos.append(storage.meta)
        views.append((0,size))
      if inplace:
        # controls, old state, new state, readout. The tile consumes each entire
        # old strip before releasing the corresponding new strip to output DMA.
        bos.insert(2,bos[1])
        views.insert(2,views[1])
      start = time.perf_counter()
      self.dev.raw.run(bos,timeout_ms=10000 if timeout is None else timeout,views=views)
      elapsed = time.perf_counter()-start
      for dest,src,size in copy_out: ctypes.memmove(dest,src,size)
    return elapsed if wait else None

  def _window(self, args, wait, timeout):
    size,batch = self.meta['size'],self.meta['batch']
    inp,out = (self.dev.packet_in,self.dev.packet_out) if batch == 1 else (self.dev.batch_in,self.dev.batch_out)
    elapsed,used = 0.0,0
    packet = bytearray(size*batch)
    transfers:list[tuple[memoryview,int,int]] = []
    pending:dict[int,list[tuple[int,int]]] = {}
    def dispatch():
      nonlocal elapsed,used,packet,transfers,pending
      inp.write(packet)
      out.write(b'\xa5'*len(packet))
      start = time.perf_counter()
      self.dev.raw.run([inp,out],timeout_ms=10000 if timeout is None else timeout)
      elapsed += time.perf_counter()-start
      result = out.read(used*size)
      for dest,offset,length in transfers: dest[:] = memoryview(result)[offset:offset+length].cast(STORAGE_FORMATS[dest.itemsize])
      packet,transfers,pending,used = bytearray(size*batch),[],{},0
    for coords,ends,bases in window_steps(self.meta,args):
      staging:list[tuple[int,int,int,int,int,bool]] = []
      spans = {}
      for i,(arg,p,base) in enumerate(zip(args,self.meta['params'],bases)):
        if p['scalar']: continue
        itemsize,step = p['itemsize'],p['step']
        if segments:=p.get('segments'):
          # The kernel addresses each guarded lane within its packed row segment.
          offset = p['offset']
          for bias,lo,hi in segments:
            staging.append((arg+(base+bias+lo)*itemsize,offset,hi-lo,itemsize,1,False))
            offset += (hi-lo)*itemsize
          continue
        if planes:=p.get('planes'):
          pitch = self.meta['window']['chunk']*itemsize
          staging.extend((arg+(base+plane)*itemsize,p['offset']+j*pitch,ends[0]-coords[0],itemsize,1,False) for j,plane in enumerate(planes))
          continue
        lo = max(0,(-base+step-1)//step)
        hi = min(p['size']//itemsize,(p['buffer_size']//itemsize-base+step-1)//step)
        if hi <= lo: continue
        address = arg+(base+lo*step)*itemsize
        staging.append((address,p['offset']+lo*itemsize,hi-lo,itemsize,step,p['write']))
        if p['write']: spans[i] = (address,address+((hi-lo-1)*step+1)*itemsize)
      # A writable window also supplies the old bytes for masked stores and may
      # read its own parameter. Scatter earlier results before reading overlapping
      # storage again. Separate writable parameter aliases are rejected by __call__.
      if any(max(lo,a) < min(hi,b) for i,(lo,hi) in spans.items() for a,b in pending.get(i,[])): dispatch()
      slot = used*size
      header = coords+ends+bases+[1]
      struct.pack_into('<'+'i'*len(header),packet,slot,*header)
      for arg,(_,_,dtype,_),p in zip(args,self.signature,self.meta['params']):
        if p['scalar']: struct.pack_into('<'+unwrap(dtype.fmt),packet,slot+p['offset'],arg)
      for address,offset,count,itemsize,step,write in staging:
        source = strided_storage_view(address,count,itemsize,step)
        offset,length = slot+offset,count*itemsize
        memoryview(packet)[offset:offset+length].cast(STORAGE_FORMATS[itemsize])[:] = source
        if write: transfers.append((source,offset,length))
      for i,span in spans.items(): pending.setdefault(i,[]).append(span)
      used += 1
      if used == batch: dispatch()
    # Remaining zero-filled slots have active=0 and perform no tensor work.
    if used: dispatch()
    return elapsed if wait else None

  def _gather(self, args, wait, timeout):
    g = self.meta['gather']
    tokens,vocab,width = g['shape']
    tm,tn,size = gather_layout(g['shape'])
    out,ids,table = (args[i] for i in g['roles'])
    elapsed = 0.0
    def dispatch(packet):
      self.dev.packet_in.write(packet)
      self.dev.packet_out.write(b'\xa5'*size)
      start = time.perf_counter()
      self.dev.raw.run([self.dev.packet_in,self.dev.packet_out],timeout_ms=10000 if timeout is None else timeout)
      return time.perf_counter()-start
    for token in range(0,tokens,tm):
      rows = min(tm,tokens-token)
      packet = bytearray(size)
      struct.pack_into('<3I',packet,0,0,rows,0)
      packet[64:64+rows*4] = ctypes.string_at(ids+token*4,rows*4)
      elapsed += dispatch(packet)
      requested = struct.unpack('<'+'i'*rows,self.dev.packet_out.read(rows*4))
      if any(r < -1 or r >= vocab for r in requested): raise RuntimeError('invalid XDNA gather row request')
      for col in range(0,width,tn):
        cols = min(tn,width-col)
        packet = bytearray(size)
        struct.pack_into('<3I',packet,0,1,rows,cols)
        for i,row in enumerate(requested):
          if row >= 0: packet[128+i*tn*4:128+(i*tn+cols)*4] = ctypes.string_at(table+(row*width+col)*4,cols*4)
        elapsed += dispatch(packet)
        result = self.dev.packet_out.read(tm*tn*4)
        for i in range(rows): ctypes.memmove(out+((token+i)*width+col)*4,result[i*tn*4:(i*tn+cols)*4],cols*4)
    return elapsed if wait else None

  def _gemm(self, args, wait, timeout):
    if (mv:=self.meta.get('matvec')) is not None:
      _,n,capacity = mv['shape']
      pos = args[mv['roles'][3]]
      if type(pos) is not int or not 0 <= pos < capacity: raise ValueError('XDNA matvec position outside compiled bounds')
      # Layout is fixed at compile time. Only the live K range is submitted.
      g = {'shape':[1,n,capacity],'roles':mv['roles'][:3],'strides':[[0,1],[n,1]],'k_axes':[[pos+1,1,n]]}
    else: g = self.meta['gemm']
    itemsize = gemm_input_itemsize(g)
    tm,tn,tk,aoff,boff,size = gemm_layout(g['shape'],itemsize,g.get('tile_k',64))
    output_size = self.meta.get('output_size',size)
    a,b,c = (args[i] for i in g['roles'])
    (am,ak),(bk,bn) = g['strides']
    n = g['shape'][1]
    batch = self.meta['batch']
    inp,out = (self.dev.packet_in,self.dev.packet_out) if batch == 1 else (self.dev.batch_in,self.dev.batch_out)
    # The driver syncs whole buffer objects. A batch of compact FP32 result
    # tiles fits the existing single-packet output allocation.
    if output_size < size and batch*output_size <= MAX_PACKET_BYTES: out = self.dev.packet_out
    compute_tiles = g.get('compute_tiles',1)
    per_tile = batch//compute_tiles
    axes = reduction_axes(g)
    k_packets = prod(d for d,_,_ in axes[:-1])*ceildiv(axes[-1][0],tk)
    elapsed,used = 0.0,0
    packet = bytearray(size*batch)
    finished:list[tuple[int,int,int,int,int]] = []
    def dispatch():
      inp.write(packet)
      out.write(b'\xa5'*(batch*output_size))
      start = time.perf_counter()
      self.dev.raw.run([inp,out],timeout_ms=10000 if timeout is None else timeout)
      duration = time.perf_counter()-start
      result = out.read(((compute_tiles-1)*per_tile+used)*output_size)
      for slot,row,col,rows,cols in finished:
        for r in range(rows):
          begin = slot*output_size+r*tn*4
          ctypes.memmove(c+4*((row+r)*n+col),result[begin:begin+cols*4],cols*4)
      return duration
    for row,rows,abase,bbase,columns in gemm_output_tiles(g,mv,b,tm,tn,tk):
      for ki,(ashift,bshift,depth,reset) in enumerate(reduction_tiles(g,tk)):
        for lane,col,cols,panel in columns:
          slot = lane*per_tile+used
          base = slot*size
          struct.pack_into('<4I',packet,base,rows,cols,depth,int(reset))
          pack_rectangle(packet,base+aoff,a+itemsize*(abase+ashift),rows,depth,am,ak,tk,itemsize)
          if panel is None:
            pack_rectangle(packet,base+boff,b+itemsize*(bbase+bshift+col*bn),depth,cols,bk,bn,tn,itemsize)
          else:
            start,length = bshift*tn*2,depth*tn*2
            packet[base+boff:base+boff+length] = panel[start:start+length]
          if ki+1 == k_packets: finished.append((slot,row,col,rows,cols))
        used += 1
        if used == per_tile:
          elapsed += dispatch()
          packet,used,finished = bytearray(size*batch),0,[]
    # Unused packets have zero headers: no multiply, accumulator reset, or result.
    if used: elapsed += dispatch()
    return elapsed if wait else None

def pack_bf16_panel(address:int, k:int, cols:int, pitch:int) -> memoryview:
  """Transpose adjacent BF16 weight columns into the row-major layout consumed by the tile."""
  if k < 1 or not 0 < cols <= pitch: raise ValueError('invalid XDNA BF16 panel dimensions')
  source = ctypes.string_at(address,2*k*cols)
  packed = bytearray(2*k*pitch)
  for col in range(cols):
    start,end = 2*k*col,2*k*(col+1)
    # Copy both bytes separately with bulk strided slices. This also copies NaN payloads verbatim.
    packed[2*col::2*pitch] = source[start:end:2]
    packed[2*col+1::2*pitch] = source[start+1:end:2]
  return memoryview(packed)

def gemm_output_tiles(g,mv,b,tm,tn,tk):
  m,n,k = g['shape']
  lanes = g.get('compute_tiles',1)
  def column_groups(weight_address:int|None=None):
    for first in range(0,n,tn*lanes):
      group = []
      for lane,col in enumerate(range(first,min(n,first+tn*lanes),tn)):
        cols = min(tn,n-col)
        panel = pack_bf16_panel(weight_address+2*col*k,k,cols,tn) if weight_address is not None else None
        group.append((lane,col,cols,panel))
      yield group
  if (XDNA_BF16_PANELS and g.get('input_dtype') == 'bfloat16' and k > tk and tn > 1 and len(reduction_axes(g)) == 1 and g['strides'][1] == [1,k] and
      2*k*tn*lanes <= MAX_PACKET_BYTES*MAX_GEMM_BATCH):
    # Visit all independent output rows while the same weight panels are live.
    # Only validated dense columns are adjacent in host memory. Their first element may have a nonzero base.
    abase,bbase = g['bases']
    for columns in column_groups(b+2*bbase):
      for r in range(0,m,tm): yield r,min(tm,m-r),abase+r*g['strides'][0][0],bbase,columns
  else:
    if mv is not None: rows = ((h,1,evaluate(mv['bases'][0],(),(h,)),evaluate(mv['bases'][1],(),(h,))) for h in range(mv['shape'][0]))
    else: rows = ((r,min(tm,m-r),g['bases'][0]+r*g['strides'][0][0],g['bases'][1]) for r in range(0,m,tm))
    for row,count,abase,bbase in rows:
      for columns in column_groups(): yield row,count,abase,bbase,columns

STORAGE_FORMATS:dict[int,Literal['B','H','I','Q']] = {1:'B',2:'H',4:'I',8:'Q'}

def strided_storage_view(address:int, count:int, itemsize:int, step:int) -> memoryview:
  """Borrow the proven valid span, using unsigned storage so copies preserve every bit."""
  if count < 1 or step < 1 or itemsize not in (1,2,4,8): raise ValueError('invalid strided XDNA storage view')
  # Stop at the final selected element, without including the gap after it.
  span = ((count-1)*step+1)*itemsize
  return memoryview((ctypes.c_ubyte*span).from_address(address)).cast('B').cast(STORAGE_FORMATS[itemsize])[::step]

def pack_rectangle(packet:bytearray, offset:int, address:int, rows:int, cols:int, row_stride:int, col_stride:int, pitch:int, itemsize:int=4):
  """Copy FP32/BF16 storage as bits; all multiply/add/reduction work stays on the NPU."""
  if type(itemsize) is not int or itemsize not in (2,4): raise ValueError('invalid XDNA rectangle element size')
  if min(rows,cols,row_stride,col_stride,offset) < 0 or pitch < cols: raise ValueError('invalid XDNA rectangle layout')
  if not rows or not cols: return
  dest_size = ((rows-1)*pitch+cols)*itemsize
  if offset+dest_size > len(packet): raise ValueError('XDNA rectangle outside packet')
  if col_stride == 1 and (rows == 1 or row_stride == cols == pitch):
    packet[offset:offset+rows*cols*itemsize] = ctypes.string_at(address,rows*cols*itemsize)
    return
  source = strided_storage_view(address,(rows-1)*row_stride+(cols-1)*col_stride+1,itemsize,1)
  dest = memoryview(packet)[offset:offset+dest_size].cast(STORAGE_FORMATS[itemsize])
  if col_stride == 1:
    for r in range(rows): dest[r*pitch:r*pitch+cols] = source[r*row_stride:r*row_stride+cols]
  elif row_stride == 1:
    for c in range(cols): dest[c::pitch] = source[c*col_stride:c*col_stride+rows]
  elif col_stride == 0:
    for r in range(rows): dest[r*pitch:r*pitch+cols] = memoryview(source[r*row_stride:r*row_stride+1].tobytes()*cols).cast(STORAGE_FORMATS[itemsize])
  else:
    for r in range(rows):
      dest[r*pitch:r*pitch+cols] = source[r*row_stride:r*row_stride+(cols-1)*col_stride+1:col_stride]

class XDNAPointer(int):
  """CPU-accessible address with the owning driver BO and the bounds of this view."""
  bo:XDNABuffer
  nbytes:int
  offset:int
  def __new__(cls,address:int,bo:XDNABuffer,nbytes:int,offset:int=0):
    if offset < 0 or nbytes < 0 or offset+nbytes > bo.size: raise ValueError('XDNA pointer outside buffer')
    ptr = int.__new__(cls,address)
    ptr.bo,ptr.nbytes,ptr.offset = bo,nbytes,offset
    return ptr

class XDNAAllocator(HostAllocator):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    self.dev.raw.check_open()
    # Host timeline storage must outlive driver teardown: other allocators can
    # still inspect it while Python destroys mapped buffers during shutdown.
    if options.host or options.external_ptr is not None: return super()._alloc(size, options)
    with self.dev.raw.lock:
      bo = self.dev.raw.alloc(size)
      assert bo.mapping is not None
      address = ctypes.addressof(ctypes.c_char.from_buffer(bo.mapping))
      return BufferStorage(XDNAPointer(address,bo,size), bo, MMIOInterface(address, size, fmt='B'))

  def _offset(self, buf:int, size:int, offset:int) -> int:
    if isinstance(buf,XDNAPointer):
      if offset < 0 or size < 0 or offset+size > buf.nbytes: raise ValueError('XDNA view outside parent')
      return XDNAPointer(buf+offset,buf.bo,size,buf.offset+offset)
    return super()._offset(buf,size,offset)

  def _free(self, storage:BufferStorage, options:BufferSpec):
    if self.dev.raw.pid != os.getpid(): return
    if isinstance(storage.meta,XDNABuffer):
      with self.dev.raw.lock: storage.meta.close()
    else: super()._free(storage,options)

  def free(self, storage:BufferStorage, size:int, options:BufferSpec|None=None):
    if self.dev.raw.fd >= 0: super().free(storage,size,options)

class XDNADevice(Compiled):
  renderers = [XDNARenderer]
  def __init__(self, device:str):
    ordinal = int(device.split(':')[1]) if ':' in device else 0
    self.raw = XDNA(f'/dev/accel/accel{ordinal}', context_cache=getenv('XDNA_CONTEXT_CACHE', 2))
    try:
      pci = pathlib.Path(f'/sys/class/accel/accel{ordinal}/device')
      if int((pci/'vendor').read_text(), 0) != 0x1022 or int((pci/'device').read_text(), 0) != 0x17f0:
        raise RuntimeError("XDNA currently targets AMD PCI device 1022:17f0 (XDNA2/AIE2P)")
      if (pci/'device_type').read_text().strip() != '0': raise RuntimeError("XDNA requires the amdxdna KMQ submission interface")
      if self.raw.metadata.cols != 8 or self.raw.metadata.core.row_count != 4:
        raise RuntimeError("this XDNA backend currently targets the 8-column XDNA2 array")
      self.packet_in, self.packet_out = self.raw.alloc(MAX_PACKET_BYTES), self.raw.alloc(MAX_PACKET_BYTES)
      # Keep unbatched kernels' cache-sync footprint small.
      self.batch_in, self.batch_out = self.raw.alloc(MAX_PACKET_BYTES*MAX_GEMM_BATCH), self.raw.alloc(MAX_PACKET_BYTES*MAX_GEMM_BATCH)
      super().__init__(device, XDNAAllocator(self), XDNAProgram, arch='aie2p')
    except BaseException:
      self.raw.close()
      raise

  def finalize(self):
    if self.raw.fd < 0 or self.raw.pid != os.getpid(): return
    try: super().finalize()
    finally: self.raw.close()
