"""Direct Linux amdxdna KMQ interface. No XRT, HRX, or vendor userspace runtime.

ABI: Linux include/uapi/drm/{amdxdna_accel.h,drm.h}. Layouts are checked against
the Nix-pinned C headers by test_xdna.py. Only x86-64 little-endian is supported.
"""
from __future__ import annotations
import ctypes as ct, errno, fcntl, functools, mmap, os, platform, struct, threading, time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TypeVar

U8, U16, U32, U64 = ct.c_uint8, ct.c_uint16, ct.c_uint32, ct.c_uint64
T = TypeVar("T", bound=ct.Structure)
SHMEM, DEV_HEAP, DEV, CMD = 1, 2, 3, 4
TO_DEVICE, FROM_DEVICE = 0, 1

def serialized(fn):
  @functools.wraps(fn)
  def call(self, *args, **kwargs):
    if self.pid != os.getpid(): raise RuntimeError("an XDNA device cannot be reused after fork; open it in the child")
    with self.lock: return fn(self, *args, **kwargs)
  return call

def map_heap(fd:int, size:int, offset:int) -> tuple[mmap.mmap, int]:
  """Firmware requires heap-size alignment. MAP_FIXED replaces only our own reservation."""
  reservation = mmap.mmap(-1, size*2, flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ|mmap.PROT_WRITE)
  base = ct.addressof(ct.c_char.from_buffer(reservation))
  displacement = -base % size
  native_mmap = ct.CDLL(None, use_errno=True).mmap
  native_mmap.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_int64]
  native_mmap.restype = ct.c_void_p
  if native_mmap(base+displacement, size, mmap.PROT_READ|mmap.PROT_WRITE, mmap.MAP_SHARED|0x10, fd, offset) == ct.c_void_p(-1).value:
    error = ct.get_errno()
    reservation.close()
    raise OSError(error, f"aligned XDNA heap mmap: {os.strerror(error)}")
  return reservation, displacement

class QoS(ct.Structure):
  _fields_ = [(n, U32) for n in ("gops", "fps", "dma_bandwidth", "latency", "frame_exec_time", "priority")]
class CreateContext(ct.Structure):
  _fields_ = [(n, U64) for n in ("ext", "ext_flags", "qos_p")] + [(n, U32) for n in
    ("umq_bo", "log_buf_bo", "max_opc", "num_tiles", "mem_size", "umq_doorbell", "handle", "syncobj_handle")]
class Handle(ct.Structure):
  _fields_ = [("handle", U32), ("pad", U32)]
class ConfigContext(ct.Structure):
  _fields_ = [("handle", U32), ("param_type", U32), ("param_val", U64), ("param_val_size", U32), ("pad", U32)]
class CreateBO(ct.Structure):
  _fields_ = [("flags", U64), ("vaddr", U64), ("size", U64), ("type", U32), ("handle", U32)]
class BOInfo(ct.Structure):
  _fields_ = [("ext", U64), ("ext_flags", U64), ("handle", U32), ("pad", U32),
              ("map_offset", U64), ("vaddr", U64), ("xdna_addr", U64)]
class SyncBO(ct.Structure):
  _fields_ = [("handle", U32), ("direction", U32), ("offset", U64), ("size", U64)]
class ExecCmd(ct.Structure):
  _fields_ = [("ext", U64), ("ext_flags", U64), ("hwctx", U32), ("type", U32), ("cmd_handles", U64),
              ("args", U64), ("cmd_count", U32), ("arg_count", U32), ("seq", U64)]
class GetInfo(ct.Structure):
  _fields_ = [("param", U32), ("buffer_size", U32), ("buffer", U64)]
class Version(ct.Structure):
  _fields_ = [("major", U32), ("minor", U32)]
class TileMetadata(ct.Structure):
  _fields_ = [(n, U16) for n in ("row_count", "row_start", "dma_channel_count", "lock_count", "event_reg_count")] + [("pad", U16*3)]
class Metadata(ct.Structure):
  _fields_ = [("col_size", U32), ("cols", U16), ("rows", U16), ("version", Version),
              ("core", TileMetadata), ("mem", TileMetadata), ("shim", TileMetadata)]
class Clock(ct.Structure):
  _fields_ = [("name", ct.c_char*16), ("freq_mhz", U32), ("pad", U32)]
class Clocks(ct.Structure):
  _fields_ = [("mp_npu_clock", Clock), ("h_clock", Clock)]
class Firmware(ct.Structure):
  _fields_ = [(n, U32) for n in ("major", "minor", "patch", "build")]
class TimelineWait(ct.Structure):
  _fields_ = [("handles", U64), ("points", U64), ("timeout_nsec", ct.c_int64),
              ("count_handles", U32), ("flags", U32), ("first_signaled", U32), ("pad", U32), ("deadline_nsec", U64)]

def ioctl_number(nr:int, cls:type[ct.Structure], direction:int=3) -> int:
  return (direction << 30) | (ct.sizeof(cls) << 16) | (ord('d') << 8) | nr

def ioctl(fd:int, nr:int, arg:T, direction:int=3) -> T:
  data = bytearray(arg)
  try: fcntl.ioctl(fd, ioctl_number(nr, type(arg), direction), data, True)
  except OSError as e: raise OSError(e.errno, f"amdxdna {type(arg).__name__}: {e.strerror}") from e
  ct.memmove(ct.addressof(arg), bytes(data), len(data))
  return arg

def start_cu_packet(inst_addr:int, inst_words:int, addresses:list[int]) -> bytes:
  """MLIR-AIE's ERT_START_CU argument layout, not a general xclbin ABI."""
  if not 0 < inst_words <= 0xffffffff: raise ValueError("instruction count must be a positive u32")
  if any(not 0 <= a < 2**64 for a in [inst_addr, *addresses]): raise ValueError("address outside u64 range")
  payload = struct.pack('<QQI', 3, inst_addr, inst_words) + b''.join(struct.pack('<Q', a) for a in addresses)
  count = 1 + len(payload)//4  # CU mask + arguments, excluding the header.
  if count > 0x7ff: raise ValueError("ERT packet too large")
  return struct.pack('<II', 1 | (count << 12) | (3 << 28), 1) + payload

class XDNABuffer:
  def __init__(self, device:XDNA, size:int, kind:int):
    if size <= 0: raise ValueError("buffer size must be positive")
    self.device, self.size, self.kind = device, (size+4095)//4096*4096, kind
    self.handle, self.offset, self.address = 0, 0, 0
    self.mapping:mmap.mmap|None = None
    if kind == DEV and device.heap is None: raise RuntimeError("device heap must exist before a DEV allocation")
    try:
      self.handle = ioctl(device.fd, 0x43, CreateBO(size=self.size, type=kind)).handle
      if not self.handle: raise RuntimeError("driver returned an invalid buffer handle")
      info = ioctl(device.fd, 0x44, BOInfo(handle=self.handle))
      if kind == DEV:
        assert device.heap is not None
        self.offset = info.xdna_addr - device.heap.address
        if not 0 <= self.offset <= device.heap.size-self.size: raise RuntimeError("DEV allocation outside mapped heap")
        self.offset += device.heap.offset
        self.mapping = device.heap.mapping
      elif kind == DEV_HEAP:
        self.mapping, self.offset = map_heap(device.fd, self.size, info.map_offset)
      else:
        self.mapping = mmap.mmap(device.fd, self.size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ|mmap.PROT_WRITE, offset=info.map_offset)
      info = ioctl(device.fd, 0x44, BOInfo(handle=self.handle))
      assert self.mapping is not None
      host = ct.addressof(ct.c_char.from_buffer(self.mapping))+self.offset
      if kind != CMD and info.vaddr != host: raise RuntimeError("driver returned an inconsistent host mapping")
      self.address = host if kind == SHMEM and info.xdna_addr == 2**64-1 else info.xdna_addr
      if self.address == 2**64-1 and kind != CMD: raise RuntimeError("driver returned an invalid device address")
    except BaseException as error:
      try: self.close()
      except Exception as cleanup: error.add_note(f"XDNA buffer cleanup also failed: {cleanup}")
      raise
    device.buffers.append(self)

  @property
  def lock(self): return self.device.lock
  @property
  def pid(self): return self.device.pid

  def _check(self, size:int, offset:int):
    self.device.check_open()
    if not self.handle or self.mapping is None: raise RuntimeError("buffer is closed")
    if offset < 0 or size < 0 or offset+size > self.size: raise ValueError("buffer access out of bounds")

  @serialized
  def write(self, data:bytes|bytearray|memoryview, offset:int=0):
    self._check(len(data), offset)
    assert self.mapping is not None
    self.mapping[self.offset+offset:self.offset+offset+len(data)] = data

  @serialized
  def read(self, size:int, offset:int=0) -> bytes:
    self._check(size, offset)
    assert self.mapping is not None
    return self.mapping[self.offset+offset:self.offset+offset+size]

  @serialized
  def sync(self, direction:int, offset:int=0, size:int|None=None):
    if size is None: size = self.size-offset
    self._check(size,offset)
    if direction not in (TO_DEVICE, FROM_DEVICE): raise ValueError("invalid sync direction")
    if direction == FROM_DEVICE and self.device.from_sync_supported is False: direction = TO_DEVICE
    try: ioctl(self.device.fd, 0x45, SyncBO(handle=self.handle, direction=direction, offset=offset, size=size))
    except OSError as e:
      # Some KMQ drivers reserve FROM_DEVICE for debug BOs. For ordinary BOs,
      # the TO_DEVICE path uses x86 clflush (writeback AND invalidate), which also
      # provides the required post-completion invalidation. Never ignore a failure.
      if direction != FROM_DEVICE or e.errno != errno.EINVAL: raise
      ioctl(self.device.fd, 0x45, SyncBO(handle=self.handle, direction=TO_DEVICE, offset=offset, size=size))
      self.device.from_sync_supported = False

  @serialized
  def close(self):
    if self.handle and self.device.fd >= 0: self.device.check_open()
    if self.mapping is not None and self.kind != DEV: self.mapping.close()
    self.mapping = None
    if self.handle:
      handle, self.handle = self.handle, 0
      if self.device.fd >= 0: ioctl(self.device.fd, 0x09, Handle(handle=handle), 1)
    if self in self.device.buffers: self.device.buffers.remove(self)

@dataclass
class XDNAContext:
  handle:int = 0
  syncobj:int = 0
  buffers:list[XDNABuffer] = field(default_factory=list)
  instructions:XDNABuffer|None = None
  command:XDNABuffer|None = None
  instruction_words:int = 0

class XDNA:
  """A bounded cache of KMQ contexts, with serialized, synchronous dispatch."""
  def __init__(self, path:str='/dev/accel/accel0', context_cache:int=2):
    if platform.system() != 'Linux' or platform.machine() != 'x86_64': raise RuntimeError("XDNA currently requires Linux x86-64")
    if type(context_cache) is not int or not 1 <= context_cache <= 8: raise ValueError("context cache capacity must be 1..8")
    self.fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
    self.pid = os.getpid()
    self.from_sync_supported:bool|None = None
    self.lock = threading.RLock()
    self.buffers:list[XDNABuffer] = []
    self.heap:XDNABuffer|None = None
    self.context_cache = context_cache
    self.contexts:OrderedDict[tuple[bytes, bytes, int], XDNAContext] = OrderedDict()
    self.active:XDNAContext|None = None
    self.pending:XDNAContext|None = None
    self.cleanup_failed = False
    try: self.metadata = self.query(1, Metadata)
    except BaseException:
      os.close(self.fd)
      self.fd = -1
      raise

  @serialized
  def query(self, param:int, cls:type[T]) -> T:
    self.check_open()
    result = cls()
    arg = ioctl(self.fd, 0x47, GetInfo(param=param, buffer_size=ct.sizeof(result), buffer=ct.addressof(result)))
    if arg.buffer_size != ct.sizeof(result): raise RuntimeError(f"unexpected {cls.__name__} ABI size {arg.buffer_size}")
    return result

  @serialized
  def alloc(self, size:int, kind:int=SHMEM) -> XDNABuffer:
    self.check_open()
    return XDNABuffer(self, size, kind)

  def check_open(self):
    if self.fd < 0: raise RuntimeError("device is closed")
    if self.pid != os.getpid(): raise RuntimeError("an XDNA device cannot be reused after fork; open it in the child")

  def _destroy_context(self, ctx:XDNAContext):
    # The driver can resolve the PDI handle again after recovery/resume. Keep all
    # BOs alive until the hardware context is successfully destroyed.
    if ctx.handle:
      ioctl(self.fd, 0x41, Handle(handle=ctx.handle))
      ctx.handle = 0
    if ctx.syncobj:
      ioctl(self.fd, 0xc0, Handle(handle=ctx.syncobj))
      ctx.syncobj = 0
    while ctx.buffers:
      ctx.buffers[-1].close()
      ctx.buffers.pop()

  def _evict(self, key:tuple[bytes, bytes, int]):
    ctx = self.contexts[key]
    if self.active is ctx: self.active = None
    self._destroy_context(ctx)
    del self.contexts[key]

  @serialized
  def unload(self):
    self.active = None
    errors = []
    for key in list(self.contexts):
      try: self._evict(key)
      except Exception as e: errors.append(e)
    if self.pending is not None:
      try:
        self._destroy_context(self.pending)
        self.pending = None
      except Exception as e: errors.append(e)
    if errors:
      self.cleanup_failed = True
      raise ExceptionGroup("XDNA context cleanup failed", errors)

  def _unload_after_error(self, error:BaseException):
    try: self.unload()
    except Exception as cleanup:
      error.add_note(f"XDNA context cleanup also failed: {cleanup}")
      # A context that could not be destroyed must not execute another command.
      try: self.close()
      except Exception as cleanup: error.add_note(f"XDNA device cleanup also failed: {cleanup}")

  @serialized
  def load(self, pdi:bytes, instructions:bytes, columns:int=1):
    self.check_open()
    if self.cleanup_failed: raise RuntimeError("XDNA context cleanup incomplete; close device")
    if not isinstance(pdi, bytes) or not isinstance(instructions, bytes) or not pdi or not instructions or len(instructions)%4:
      raise ValueError("nonempty PDI and word-aligned instruction bytes required")
    if type(columns) is not int or not 0 < columns <= self.metadata.cols: raise ValueError("invalid column count")
    key = (pdi, instructions, columns)
    if key in self.contexts:
      self.active = self.contexts[key]
      self.contexts.move_to_end(key)
      return
    try:
      if len(self.contexts) >= self.context_cache: self._evict(next(iter(self.contexts)))
      if self.heap is None: self.heap = self.alloc(64*1024*1024, DEV_HEAP)
      self.pending = entry = XDNAContext()
      qos = QoS(priority=0x200)
      while True:
        try:
          ctx = ioctl(self.fd, 0x40, CreateContext(qos_p=ct.addressof(qos), num_tiles=columns*self.metadata.core.row_count))
          break
        except OSError as e:
          # Firmware resource exhaustion can surface as EINVAL. Retry only CREATE,
          # only after releasing one of our idle entries, and never after a timeout.
          if not self.contexts or e.errno not in (errno.EINVAL, errno.EBUSY, errno.ENOSPC, errno.ENOMEM): raise
          self._evict(next(iter(self.contexts)))
      entry.handle, entry.syncobj = ctx.handle, ctx.syncobj_handle
      if not entry.handle or not entry.syncobj: raise RuntimeError("driver returned an invalid hardware context or syncobj")
      pdi_bo = self.alloc(len(pdi), DEV)
      entry.buffers.append(pdi_bo)
      pdi_bo.write(pdi)
      pdi_bo.sync(TO_DEVICE)
      config = ct.create_string_buffer(struct.pack('<4HIB3x', 1, 0, 0, 0, pdi_bo.handle, 0), 16)
      ioctl(self.fd, 0x42, ConfigContext(handle=entry.handle, param_val=ct.addressof(config), param_val_size=16))
      entry.instructions = self.alloc(len(instructions), DEV)
      entry.buffers.append(entry.instructions)
      entry.instructions.write(instructions)
      entry.instructions.sync(TO_DEVICE)
      entry.command = self.alloc(4096, CMD)
      entry.buffers.append(entry.command)
      entry.instruction_words = len(instructions)//4
      self.contexts[key] = self.active = entry
      self.pending = None
    except BaseException as error:
      self._unload_after_error(error)
      raise

  @serialized
  def run(self, args:list[XDNABuffer], timeout_ms:int=10000, views:list[tuple[int,int]]|None=None):
    self.check_open()
    if (ctx := self.active) is None: raise RuntimeError("no kernel loaded")
    assert ctx.instructions is not None and ctx.command is not None
    if not 0 < timeout_ms <= 30000: raise ValueError("timeout must be 1..30000 ms")
    if any(a.device is not self or not a.handle for a in args): raise ValueError("invalid or foreign argument buffer")
    if views is None: views = [(0,a.size) for a in args]
    if len(views) != len(args) or any(type(o) is not int or type(s) is not int or o < 0 or s <= 0 or o+s > a.size or (a.address+o)%4
                                     for a,(o,s) in zip(args,views)):
      raise ValueError("invalid XDNA DMA argument view")
    packet = start_cu_packet(ctx.instructions.address, ctx.instruction_words, [a.address+o for a,(o,_) in zip(args,views)])
    ctx.command.write(packet)
    # ERT addresses are positional. EXEC_CMD reserves each backing GEM object once,
    # including when separate tensor views occupy the same allocation.
    unique = dict.fromkeys(a.handle for a in args)
    handles = (U32*(len(unique)+1))(ctx.instructions.handle, *unique)
    # In-place DMA binds the same byte range for input and output. One sync per direction covers both ports.
    sync_views = dict.fromkeys((a,offset,size) for a,(offset,size) in zip(args,views))
    for a,offset,size in sync_views: a.sync(TO_DEVICE,offset,size)
    try:
      cmd = ioctl(self.fd, 0x46, ExecCmd(hwctx=ctx.handle, cmd_handles=ctx.command.handle, cmd_count=1,
                                       args=ct.addressof(handles), arg_count=len(handles)))
      syncobj, point = U32(ctx.syncobj), U64(cmd.seq)
      wait = TimelineWait(handles=ct.addressof(syncobj), points=ct.addressof(point), timeout_nsec=time.monotonic_ns()+timeout_ms*1000000,
                          count_handles=1, flags=2)
      # KMQ completion is a standard DRM timeline syncobj. WAIT_CMD is not universal.
      while True:
        try:
          ioctl(self.fd, 0xca, wait)
          break
        except OSError as e:
          if e.errno != errno.EINTR: raise
      state = struct.unpack('<I', ctx.command.read(4))[0] & 0xf
      if state != 4: raise RuntimeError(f"NPU command completed with ERT state {state}, expected COMPLETED (4)")
      for a,offset,size in sync_views: a.sync(FROM_DEVICE,offset,size)
    except BaseException as error:
      self._unload_after_error(error)  # Never reuse a command BO after a timeout or a failed command.
      raise

  @serialized
  def close(self):
    if self.fd < 0: return
    self.check_open()
    errors = []
    try:
      try: self.unload()
      except Exception as e: errors.append(e)
      if errors:
        # Closing the file releases any context whose explicit destruction failed.
        os.close(self.fd)
        self.fd = -1
      for buf in reversed(self.buffers.copy()):
        try: buf.close()
        except Exception as e: errors.append(e)
    finally:
      if self.fd >= 0: os.close(self.fd)
      self.fd = -1
      self.heap = None
      self.contexts.clear()
      self.active = self.pending = None
    if errors: raise ExceptionGroup("XDNA cleanup failed", errors)

  def __enter__(self): return self
  def __exit__(self, *_): self.close()
