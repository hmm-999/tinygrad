from __future__ import annotations
import ctypes, json, os, pathlib, struct, time
from tinygrad.device import Compiled, Program, HostAllocator, BufferStorage, BufferSpec, MMIOInterface
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import prod, unwrap
from tinygrad.renderer import TinyELF
from tinygrad.renderer.xdna import XDNARenderer, MAX_PACKET_BYTES
from tinygrad.renderer.xdna_gemm import gemm_layout, reduction_tiles, validate_gemm
from tinygrad.renderer.xdna_gather import gather_layout, validate_gather
from tinygrad.renderer.xdna_window import validate_window, window_steps
from tinygrad.runtime.support.xdna import XDNA, XDNABuffer
from tinygrad.uop.ops import to_max_shape

def unpack_kernel(lib:bytes):
  if len(lib) < 17 or lib[:5] != b'XDNA\x01': raise ValueError("invalid XDNA executable")
  nm, np, ni = struct.unpack_from('<III', lib, 5)
  if not nm or not np or not ni or ni%4 or 17+nm+np+ni != len(lib): raise ValueError("invalid XDNA executable lengths")
  meta = json.loads(lib[17:17+nm])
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
    self.dev, self.signature = dev, obj.signature
    self.meta, self.pdi, self.instructions = unpack_kernel(obj.lib)
    if len(self.signature) != len(self.meta['params']): raise ValueError("XDNA signature mismatch")
    for (_, space, dtype, shape), p in zip(self.signature, self.meta['params']):
      if (space == AddrSpace.ALU) != p['scalar'] or prod(to_max_shape(shape))*dtype.itemsize != p['buffer_size']:
        raise ValueError("XDNA argument storage does not match its signature")
      if 'window' in self.meta and p['itemsize'] != dtype.itemsize: raise ValueError('XDNA window element size does not match its signature')

  def __call__(self, *args, global_size=(1,1,1), local_size=(1,1,1), wait=False, timeout=None):
    if global_size != (1,1,1) or local_size != (1,1,1): raise ValueError("XDNA currently uses a single tile per kernel")
    if len(args) != len(self.signature): raise ValueError("XDNA argument count mismatch")
    self.dev.raw.check_open()
    with self.dev.raw.lock:
      self.dev.raw.load(self.pdi, self.instructions)
      inp, out = self.dev.packet_in, self.dev.packet_out
      params = self.meta['params']
      # Staged copies cannot preserve dependencies between aliased parameter views.
      for i, (a, p) in enumerate(zip(args, params)):
        if p['scalar']: continue
        for b, q in zip(args[i+1:], params[i+1:]):
          if not q['scalar'] and (p['write'] or q['write']) and max(a,b) < min(a+p['buffer_size'], b+q['buffer_size']):
            raise ValueError("XDNA overlapping writable parameter views are unsupported")
      if 'gemm' in self.meta: return self._gemm(args,wait,timeout)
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

  def _window(self, args, wait, timeout):
    elapsed = 0.0
    for coords,ends,bases in window_steps(self.meta,args):
      packet,transfers = bytearray(self.meta['size']),[]
      header = coords+ends+bases
      struct.pack_into('<'+'i'*len(header),packet,0,*header)
      for arg,(_,_,dtype,_),p,base in zip(args,self.signature,self.meta['params'],bases):
        if p['scalar']: struct.pack_into('<'+unwrap(dtype.fmt),packet,p['offset'],arg)
        else:
          itemsize,step = p['itemsize'],p['step']
          lo = max(0,(-base+step-1)//step)
          hi = min(p['size']//itemsize,(p['buffer_size']//itemsize-base+step-1)//step)
          if hi <= lo: continue
          for start,end in ([(lo,hi)] if step == 1 else ((i,i+1) for i in range(lo,hi))):
            offset,size = p['offset']+start*itemsize,(end-start)*itemsize
            address = arg+(base+start*step)*itemsize
            packet[offset:offset+size] = ctypes.string_at(address,size)
            if p['write']: transfers.append((address,offset,size))
      self.dev.packet_in.write(packet)
      self.dev.packet_out.write(b'\xa5'*len(packet))
      start = time.perf_counter()
      self.dev.raw.run([self.dev.packet_in,self.dev.packet_out],timeout_ms=10000 if timeout is None else timeout)
      elapsed += time.perf_counter()-start
      result = self.dev.packet_out.read(len(packet))
      for address,offset,size in transfers: ctypes.memmove(address,result[offset:offset+size],size)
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
    g = self.meta['gemm']
    m,n,_ = g['shape']
    tm,tn,tk,aoff,boff,size = gemm_layout(g['shape'])
    a,b,c = (args[i] for i in g['roles'])
    (am,ak),(bk,bn) = g['strides']
    abase,bbase = g['bases']
    elapsed = 0.0
    for row in range(0,m,tm):
      for col in range(0,n,tn):
        rows,cols = min(tm,m-row),min(tn,n-col)
        for ashift,bshift,depth,reset in reduction_tiles(g,tk):
          packet = bytearray(size)
          struct.pack_into('<4I',packet,0,rows,cols,depth,int(reset))
          pack_rectangle(packet,aoff,a+4*(abase+row*am+ashift),rows,depth,am,ak,tk)
          pack_rectangle(packet,boff,b+4*(bbase+bshift+col*bn),depth,cols,bk,bn,tn)
          self.dev.packet_in.write(packet)
          self.dev.packet_out.write(b'\xa5'*size)
          start = time.perf_counter()
          self.dev.raw.run([self.dev.packet_in,self.dev.packet_out],timeout_ms=10000 if timeout is None else timeout)
          elapsed += time.perf_counter()-start
        result = self.dev.packet_out.read(tm*tn*4)
        for r in range(rows): ctypes.memmove(c+4*((row+r)*n+col),result[r*tn*4:(r*tn+cols)*4],cols*4)
    return elapsed if wait else None

def pack_rectangle(packet:bytearray, offset:int, address:int, rows:int, cols:int, row_stride:int, col_stride:int, pitch:int):
  """Copy float32 storage as bits; all multiply/add/reduction work stays on the NPU."""
  if col_stride == 1:
    for r in range(rows): packet[offset+r*pitch*4:offset+(r*pitch+cols)*4] = ctypes.string_at(address+r*row_stride*4,cols*4)
  elif row_stride == 1:
    dest = memoryview(packet)[offset:offset+rows*pitch*4].cast('I')
    for c in range(cols): dest[c:rows*pitch:pitch] = memoryview(ctypes.string_at(address+c*col_stride*4,rows*4)).cast('I')
  else:
    for r in range(rows):
      for c in range(cols):
        start = offset+(r*pitch+c)*4
        packet[start:start+4] = ctypes.string_at(address+4*(r*row_stride+c*col_stride),4)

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
      return BufferStorage(address, bo, MMIOInterface(address, size, fmt='B'))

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
    self.raw = XDNA(f'/dev/accel/accel{ordinal}')
    try:
      pci = pathlib.Path(f'/sys/class/accel/accel{ordinal}/device')
      if int((pci/'vendor').read_text(), 0) != 0x1022 or int((pci/'device').read_text(), 0) != 0x17f0:
        raise RuntimeError("XDNA currently targets AMD PCI device 1022:17f0 (XDNA2/AIE2P)")
      if (pci/'device_type').read_text().strip() != '0': raise RuntimeError("XDNA requires the amdxdna KMQ submission interface")
      if self.raw.metadata.cols != 8 or self.raw.metadata.core.row_count != 4:
        raise RuntimeError("this XDNA backend currently targets the 8-column XDNA2 array")
      self.packet_in, self.packet_out = self.raw.alloc(MAX_PACKET_BYTES), self.raw.alloc(MAX_PACKET_BYTES)
      super().__init__(device, XDNAAllocator(self), XDNAProgram, arch='aie2p')
    except BaseException:
      self.raw.close()
      raise

  def finalize(self):
    if self.raw.fd < 0 or self.raw.pid != os.getpid(): return
    try: super().finalize()
    finally: self.raw.close()
