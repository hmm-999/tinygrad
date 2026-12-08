import ctypes as ct, errno, json, os, pathlib, shutil, struct, subprocess, sys, tempfile, threading, unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.renderer.xdna import affine_stride, affine_tiles, tile_program
from tinygrad.renderer.xdna_gemm import MAX_GEMM_BATCH
from tinygrad.runtime.ops_xdna import unpack_kernel
from tinygrad.runtime.support import xdna as x
from tinygrad.uop.ops import UOp, Ops

class TestXDNAABI(unittest.TestCase):
  @unittest.skipUnless(os.getenv('XDNA_UAPI_INCLUDE') and shutil.which('cc'), 'requires Nix-pinned Linux headers and C compiler')
  def test_layouts_against_c_header(self):
    names = {x.QoS:'amdxdna_qos_info', x.CreateContext:'amdxdna_drm_create_hwctx', x.Handle:'amdxdna_drm_destroy_hwctx',
             x.ConfigContext:'amdxdna_drm_config_hwctx', x.CreateBO:'amdxdna_drm_create_bo', x.BOInfo:'amdxdna_drm_get_bo_info',
             x.SyncBO:'amdxdna_drm_sync_bo', x.ExecCmd:'amdxdna_drm_exec_cmd', x.GetInfo:'amdxdna_drm_get_info',
             x.Version:'amdxdna_drm_query_aie_version', x.TileMetadata:'amdxdna_drm_query_aie_tile_metadata',
             x.Metadata:'amdxdna_drm_query_aie_metadata', x.Clock:'amdxdna_drm_query_clock', x.Clocks:'amdxdna_drm_query_clock_metadata',
             x.Firmware:'amdxdna_drm_query_firmware_version', x.TimelineWait:'drm_syncobj_timeline_wait'}
    checks = ['#include <stddef.h>', '#include <drm/amdxdna_accel.h>']
    for cls, name in names.items():
      checks.append(f'_Static_assert(sizeof(struct {name}) == {ct.sizeof(cls)}, "sizeof {name}");')
      checks.append(f'_Static_assert(_Alignof(struct {name}) == {ct.alignment(cls)}, "alignof {name}");')
      for field, _ in cls._fields_:
        checks.append(f'_Static_assert(offsetof(struct {name}, {field}) == {getattr(cls,field).offset}, "{name}.{field}");')
    calls = [(0x40,x.CreateContext,'AMDXDNA_CREATE_HWCTX',3), (0x41,x.Handle,'AMDXDNA_DESTROY_HWCTX',3),
             (0x42,x.ConfigContext,'AMDXDNA_CONFIG_HWCTX',3), (0x43,x.CreateBO,'AMDXDNA_CREATE_BO',3),
             (0x44,x.BOInfo,'AMDXDNA_GET_BO_INFO',3), (0x45,x.SyncBO,'AMDXDNA_SYNC_BO',3),
             (0x46,x.ExecCmd,'AMDXDNA_EXEC_CMD',3), (0x47,x.GetInfo,'AMDXDNA_GET_INFO',3),
             (0x09,x.Handle,'GEM_CLOSE',1), (0xc0,x.Handle,'SYNCOBJ_DESTROY',3), (0xca,x.TimelineWait,'SYNCOBJ_TIMELINE_WAIT',3)]
    for nr,cls,name,direction in calls:
      checks.append(f'_Static_assert(DRM_IOCTL_{name} == {x.ioctl_number(nr,cls,direction)}UL, "ioctl {name}");')
    with tempfile.TemporaryDirectory() as tmp:
      src = pathlib.Path(tmp)/'abi.c'
      src.write_text('\n'.join(checks))
      result = subprocess.run(['cc', '-std=c11', '-Werror', '-I'+os.environ['XDNA_UAPI_INCLUDE'], '-c', str(src), '-o', tmp+'/abi.o'],
                              capture_output=True, text=True)
      self.assertEqual(result.returncode, 0, result.stderr)

  def test_command_packet(self):
    packet = x.start_cu_packet(0x123456789000, 97, [0x4000001000, 0x4000002000])
    header, mask, opcode, addr, words, a, b = struct.unpack('<IIQQIQQ', packet)
    self.assertEqual((header&15, (header>>12)&0x7ff, header>>28, mask), (1, 10, 3, 1))
    self.assertEqual((opcode,addr,words,a,b), (3,0x123456789000,97,0x4000001000,0x4000002000))
    for address,words in [(-1,4), (2**64,4), (0,0), (0,2**32)]:
      with self.assertRaises(ValueError): x.start_cu_packet(address,words,[])

  def test_heap_alignment_and_mapping(self):
    size = 65536
    with tempfile.TemporaryFile() as f:
      f.truncate(size)
      mapping, offset = x.map_heap(f.fileno(), size, 0)
      try:
        self.assertEqual((ct.addressof(ct.c_char.from_buffer(mapping))+offset)%size, 0)
        self.assertTrue(0 <= offset <= len(mapping)-size)
        mapping[offset:offset+4] = b'XDNA'
        mapping[offset+size-4:offset+size] = b'tail'
        self.assertEqual(os.pread(f.fileno(),4,0), b'XDNA')
        self.assertEqual(os.pread(f.fileno(),4,size-4), b'tail')
      finally: mapping.close()

  def test_allocation_failure_closes_handle(self):
    device = SimpleNamespace(fd=123, pid=os.getpid(), buffers=[], heap=None, check_open=Mock(), lock=threading.RLock())
    def call(fd,nr,arg,direction=3):
      if nr == 0x43: return x.CreateBO(handle=42)
      if nr == 0x44: raise OSError(errno.EIO, 'get info failed')
      return arg
    with patch.object(x,'ioctl',side_effect=call) as ioctl:
      with self.assertRaises(OSError): x.XDNABuffer(device,4096,x.SHMEM)
    self.assertEqual(ioctl.call_args.args[1], 0x09)
    self.assertEqual(ioctl.call_args.args[2].handle, 42)
    self.assertEqual(device.buffers, [])

  def test_close_attempts_all_resources(self):
    dev = x.XDNA.__new__(x.XDNA)
    dev.lock = threading.RLock()
    dev.fd, dev.pid = 123, os.getpid()
    dev.contexts = {}
    dev.buffers = [Mock(), Mock()]
    dev.unload = Mock(side_effect=OSError(errno.EIO,'destroy failed'))
    with patch.object(x.os,'close') as close:
      with self.assertRaises(ExceptionGroup): dev.close()
      close.assert_called_once_with(123)
    for b in dev.buffers: b.close.assert_called_once()
    self.assertEqual(dev.fd, -1)
    dev.close()

  def test_timeout_invalidates_context(self):
    dev = x.XDNA.__new__(x.XDNA)
    dev.lock = threading.RLock()
    dev.fd, dev.pid = 123, os.getpid()
    dev.active = x.XDNAContext(handle=1, syncobj=2, instructions=SimpleNamespace(address=0x10000, handle=3),
                               instruction_words=16, command=Mock(handle=4))
    dev.unload = Mock()
    with patch.object(x,'ioctl',side_effect=[x.ExecCmd(seq=5), OSError(errno.ETIME,'timeout')]):
      with self.assertRaises(OSError): dev.run([])
    dev.unload.assert_called_once()

  def test_cache_sync_retry_preserves_the_requested_view(self):
    dev = SimpleNamespace(pid=os.getpid(),fd=123,lock=threading.RLock(),check_open=Mock(),from_sync_supported=None)
    bo = x.XDNABuffer.__new__(x.XDNABuffer)
    bo.device,bo.handle,bo.size,bo.mapping = dev,9,8192,bytearray(8192)
    with patch.object(x,'ioctl',side_effect=[OSError(errno.EINVAL,'direction'),None,None]) as op:
      bo.sync(x.FROM_DEVICE,120,288)
      bo.sync(x.FROM_DEVICE,4360,256)
      with self.assertRaisesRegex(ValueError,'out of bounds'): bo.sync(x.TO_DEVICE,8190,4)
    self.assertEqual([(arg.handle,arg.direction,arg.offset,arg.size) for _,_,arg in (c.args for c in op.call_args_list)],
                     [(9,x.FROM_DEVICE,120,288),(9,x.TO_DEVICE,120,288),(9,x.TO_DEVICE,4360,256)])

  def test_fork_guard(self):
    dev = x.XDNA.__new__(x.XDNA)
    dev.lock = threading.RLock()
    dev.fd, dev.pid = 123, -1
    with self.assertRaisesRegex(RuntimeError,'fork'): dev.alloc(4096)

class TestXDNACompilerContract(unittest.TestCase):
  @staticmethod
  def executable(meta):
    payload = json.dumps(meta).encode()
    return b'XDNA\x01'+struct.pack('<III',len(payload),3,4)+payload+b'pdi'+bytes(4)

  def test_container_rejects_bad_lengths_and_overlaps(self):
    p = dict(offset=0,size=4,scalar=False,write=True,buffer_size=4,base=0,stride=0)
    meta = dict(size=64,params=[p],tiles=[1,1],tiled=False)
    valid = self.executable(meta)
    self.assertEqual(unpack_kernel(valid)[1:], (b'pdi',bytes(4)))
    for data in (valid[:-1], valid+b'\x00', b'NOT'+valid[3:]):
      with self.assertRaises(ValueError): unpack_kernel(data)
    for change in ({'offset':64}, {'size':65}, {'size':-1}, {'offset':True}, {'write':1}, {'scalar':True}, {'stride':1}):
      with self.assertRaises(ValueError): unpack_kernel(self.executable({**meta,'params':[{**p,**change}]}))
    with self.assertRaises(ValueError): unpack_kernel(self.executable({**meta,'params':[p,p]}))
    with self.assertRaises(ValueError): unpack_kernel(self.executable({**meta,'tiles':[0,0]}))

  def test_affine_chunk_bounds(self):
    r = UOp.range(100003,0,dtype=dtypes.int32)
    a, b = UOp.param(0,dtypes.float32,(100003,)), UOp.param(1,dtypes.float32,(100003,))
    ai, bi = a.index(r), b.index(r)
    store = ai.store(bi.load()+1)
    _, trips, chunk, windows = affine_tiles([a,b,r,ai,bi,store,store.end(r)])
    self.assertEqual(trips, 100003)
    self.assertEqual(windows, {a:(0,4,4),b:(0,4,4)})
    self.assertGreater(chunk, 1)
    self.assertLessEqual(64+2*((chunk*4+63)//64*64), 16384)
    self.assertNotEqual(trips%chunk, 0)
    self.assertEqual(affine_stride(r*9+8,r),9)
    with self.assertRaises(NotImplementedError): affine_stride(r*r,r)

  def test_reduction_cannot_be_split_into_independent_chunks(self):
    r = UOp.range(100000,0,dtype=dtypes.int32)
    p = UOp.param(0,dtypes.float32,(1,))
    s = p.index(0).store(1.)
    with self.assertRaises(NotImplementedError): affine_tiles([p,r,UOp(Ops.END,src=(s,r)),s])

  def test_nested_reduction_initializes_each_chunk(self):
    r = UOp.range(2003,0,dtype=dtypes.int32)
    k = UOp.range(9,1,dtype=dtypes.int32)
    k = k.replace(src=(k.src[0].after(r),))
    self.assertEqual(affine_stride(r*9+k,r), 9)
    out, inp = UOp.param(0,dtypes.float32,(2003,)), UOp.param(1,dtypes.float32,(18027,))
    acc = UOp.param(2,dtypes.float32,(1,),addrspace=AddrSpace.REG).replace(op=Ops.BUFFER)
    init, load = acc.index(0).store(0.), acc.index(0).load()
    idx = inp.index(r*9+k)
    add = acc.index(0).store(load+idx.load())
    store = out.index(r).store(acc.index(0).load())
    prefix, suffix = [out,inp,acc,r], [k,idx,load,add,add.end(k),store,store.end(r)]
    self.assertGreater(affine_tiles(prefix+[init]+suffix)[2], 1)
    with self.assertRaises(NotImplementedError): affine_tiles(prefix+suffix)

  def test_symbolic_inner_bound_is_not_an_outer_value_dependency(self):
    r = UOp.range(9,0,dtype=dtypes.int32)
    pos = UOp.variable('pos',0,15,dtype=dtypes.int32)
    j = UOp.range(pos+1,1,dtype=dtypes.int32)
    j = j.replace(src=(j.src[0].after(r),))
    self.assertEqual(affine_stride(r*1024+j*64,r),1024)
    dependent = UOp.range(r+1,2,dtype=dtypes.int32)
    with self.assertRaises(NotImplementedError): affine_stride(dependent,r)

  def test_xdna_reduction_boundaries_do_not_materialize_broadcast_product(self):
    from tinygrad import Tensor
    from tinygrad.codegen.indexing import IndexingContext, realize_xdna_reduction
    for device in ('CPU','XDNA'):
      a,b = Tensor.empty(4,576,device=device),Tensor.empty(576,1536,device=device)
      y = (a+2)@(b+1)
      ctx = IndexingContext()
      for u in y.uop.toposort():
        if u.op is Ops.REDUCE: realize_xdna_reduction(ctx,u)
      self.assertEqual(len(ctx.non_removable),3 if device == 'XDNA' else 0)
      self.assertTrue(all(u.numel() <= 576*1536 for u in ctx.non_removable))
      self.assertEqual(ctx.realize_map,ctx.non_removable)

  def test_packet_capacity(self):
    for size in (0,63,16448):
      with self.assertRaises(ValueError): tile_program(size)
      with self.assertRaises(ValueError): tile_program(64,output_size=size)
    self.assertIn('stack_size = 8192', tile_program(64))
    for batch in (0,17,True):
      with self.assertRaises(ValueError): tile_program(64,batch)
    for batch,tiles in ((1,2),(3,2),(16,3),(16,False)):
      with self.assertRaises(ValueError): tile_program(64,batch,compute_tiles=tiles)

  def test_two_tile_dma_extents_and_completion(self):
    mlir = tile_program(13504,16,384,2)
    self.assertEqual(mlir.count('aie.core('),2)
    self.assertIn('%in[0,0,0,0][1,1,1,108032]',mlir)
    self.assertIn('%in[0,0,0,108032][1,1,1,108032]',mlir)
    self.assertIn('%out[0,0,0,0][1,1,1,3072]',mlir)
    self.assertIn('%out[0,0,0,3072][1,1,1,3072]',mlir)
    for lane in (0,1):
      self.assertGreater(mlir.index(f'aiex.npu.dma_wait {{symbol = @output{lane}}}'),mlir.rindex('aiex.npu.dma_memcpy_nd'))

@unittest.skipUnless(os.getenv('RUN_XDNA') == '1', 'set RUN_XDNA=1 for real NPU execution')
class TestXDNAHardware(unittest.TestCase):
  def check_pointwise_dma(self):
    import numpy as np
    from tinygrad import Context, Device, Tensor
    count = 6144
    data = np.random.default_rng(691).integers(-32768,32768,count+64,dtype=np.int16)
    src = Tensor(data.copy(),device='XDNA').realize()
    dst = Tensor(np.full(count+32,123456,np.int32),device='XDNA').realize()
    raw = Device['XDNA'].raw
    with Context(XDNA_POINTWISE=1), patch.object(raw,'run',wraps=raw.run) as submit:
      dst[16:-16].assign(src[32:-32].cast(dtypes.int32)*3+7).realize()
    self.assertEqual(submit.call_count,1)
    self.assertEqual(submit.call_args.kwargs['views'],[(64,count*2),(64,count*4)])
    expected = np.full(count+32,123456,np.int32)
    expected[16:-16] = data[32:-32].astype(np.int32)*3+7
    np.testing.assert_array_equal(dst.numpy(),expected)
    np.testing.assert_array_equal(src.numpy(),data)

  def check_segmented_row_pack(self):
    import numpy as np
    from tinygrad import Device, Tensor
    rng = np.random.default_rng(82)
    rows = 19  # one full two-tile batch and a partially filled batch
    # Unique, exactly representable values make this a bitwise layout check across both tiles.
    backing = (rng.permutation(3*rows*128+32).astype(np.float32)-4096)*0.125
    tails = rng.standard_normal((rows,3),dtype=np.float32)
    src = Tensor(backing.copy(),device='XDNA').realize()
    tail = Tensor(tails,device='XDNA').realize()
    dst = Tensor(np.full(rows*387+32,71.,dtype=np.float32),device='XDNA').realize()
    q,k,v = (p.reshape(rows,128) for p in src[16:-16].split(rows*128))
    raw = Device['XDNA'].raw
    with patch.object(raw,'run',wraps=raw.run) as submit:
      dst[16:-16].reshape(rows,387).assign((q*3).cat(k*-2,v+5,tail,dim=1)).realize()
    self.assertEqual(submit.call_count,2)
    q0,k0,v0 = backing[16:-16].reshape(3,rows,128)
    result = dst.numpy()
    np.testing.assert_array_equal(result[16:-16].reshape(rows,387),np.concatenate((q0*3,k0*-2,v0+5,tails),axis=1))
    np.testing.assert_array_equal(np.concatenate((result[:16],result[-16:])),71.)
    np.testing.assert_array_equal(src.numpy(),backing)

  def check_packed_q8(self):
    import numpy as np
    from tinygrad import Tensor, TinyJit
    from tinygrad.renderer.xdna_q8 import q8_gemv
    from test.device.xdna.test_xdna_q8 import inputs
    tiles,weights,x = inputs(64)
    packed = Tensor(tiles,device='XDNA').realize()
    @TinyJit
    def project(a): return q8_gemv(a,packed,implementation='vector').realize()
    for scale in (1.,-0.5,0.25,-2.):
      activation = x*scale
      result = project(Tensor(activation,device='XDNA').realize()).numpy()
      expected = weights.astype(np.float64) @ activation.astype(np.float64)
      np.testing.assert_allclose(result,expected,rtol=3e-5,atol=5e-3)

    # Two groups of four tiles exercise row reordering and reuse of the weight DMA descriptor.
    four_tiles,dense,values = inputs(256)
    four_weights = Tensor(four_tiles,device='XDNA').realize()
    activation = Tensor(values,device='XDNA').realize()
    one = q8_gemv(activation,four_weights,cores=1).numpy()
    four = q8_gemv(activation,four_weights,cores=4).numpy()
    np.testing.assert_array_equal(four,one)
    np.testing.assert_allclose(four,dense.astype(np.float64) @ values.astype(np.float64),rtol=3e-5,atol=5e-3)

    # Each of the eight chunks takes the scalar range guard, first on an activation and then on a BF16 scale.
    for extreme_activation in (True,False):
      a = x.copy()
      if extreme_activation: a[::256] = 2**25
      else: tiles[:,:,:512].view('<u2')[:,:,0] = 0x2e80
      activation,packed = Tensor(a,device='XDNA').realize(),Tensor(tiles.copy(),device='XDNA').realize()
      scalar = q8_gemv(activation,packed,implementation='scalar').numpy()
      vector = q8_gemv(activation,packed,implementation='vector').numpy()
      self.assertTrue(np.isfinite(scalar).all())
      np.testing.assert_array_equal(vector,scalar)

  def check_gated_delta(self):
    import numpy as np
    from tinygrad import Tensor, TinyJit
    from tinygrad.renderer.xdna_delta import delta_step
    rng = np.random.default_rng(35)
    controls = rng.standard_normal((16,387),dtype=np.float32) * 0.05
    controls[:,384:386] = rng.uniform(0.1,0.9,(16,2))
    ctrl = Tensor.empty(16,387,device='XDNA').realize()
    owner = Tensor(np.full(16*128*128+32,73.,np.float32),device='XDNA').realize()
    def state_view(backing): return backing[16:-16].reshape(16,128,128)
    history = state_view(owner)
    @TinyJit
    def step(c,h):
      state,out = delta_step(c,state_view(h))
      return state.realize(out),out
    @TinyJit
    def advance(c,h):
      # Only the readout escapes the graph. The next token must still see the updated state.
      return delta_step(c,state_view(h),inplace=True)[1].realize()
    for i in range(4):
      controls[:,386] = (np.arange(16)+i)%2
      if i%2 == 0:
        old = rng.standard_normal((16,128,128),dtype=np.float32)
        old[controls[:,386]==1] = np.nan
        owner._buffer().host[64:-64] = memoryview(old).cast('B')
      else: old = history.numpy().copy()
      ctrl._buffer().host[:] = memoryview(controls).cast('B')
      state,out = step(ctrl,owner)
      np.testing.assert_array_equal(history.numpy(),old)
      updated = advance(ctrl,owner)
      np.testing.assert_array_equal(history.numpy(),state.numpy())
      np.testing.assert_array_equal(updated.numpy(),out.numpy())
      backing = owner.numpy()
      np.testing.assert_array_equal(backing[16:-16].reshape(history.shape),state.numpy())
      np.testing.assert_array_equal(np.concatenate((backing[:16],backing[-16:])),73.)
      q,k,v = np.split(controls[:,:384].astype(np.float64),3,axis=1)
      decayed = np.where(controls[:,386,None,None]!=0,0.0,old.astype(np.float64))*controls[:,384,None,None]
      delta = (v-np.einsum('hvk,hk->hv',decayed,k))*controls[:,385,None]
      expected = decayed+delta[:,:,None]*k[:,None,:]
      np.testing.assert_allclose(state.numpy(),expected,rtol=2e-5,atol=1e-6)
      np.testing.assert_allclose(out.numpy(),np.einsum('hvk,hk->hv',expected,q),rtol=2e-5,atol=1e-6)

  def check_packed_q4k(self):
    import numpy as np
    from extra.xdna.q4k_weights import decode_q4k
    from tinygrad import Tensor
    from tinygrad.renderer.xdna_q4k import q4k_gemv
    rng = np.random.default_rng(92)
    tiles = rng.integers(0,256,size=(4,8,4736),dtype=np.uint8)
    # Two exact BF16 superblock factors keep the sums within FP32's integer precision on the sparse input.
    tiles[...,4608:4672].view('<u2')[:] = 0x3a80
    tiles[...,4672:].view('<u2')[:] = 0xbb00
    x = np.zeros(2048,dtype=np.float32)
    x[[0,255,256,1023,2047]] = [1,-1,2,-2,1]
    expected = decode_q4k(tiles).astype(np.float64) @ x.astype(np.float64)
    weights = Tensor(tiles,device='XDNA').realize()
    result = q4k_gemv(Tensor(x,device='XDNA'),weights).numpy()
    np.testing.assert_array_equal(result,expected)
    # Force the scalar range guard in every K chunk, once via activation and once via BF16 scale.
    for extreme_input in (True,False):
      x = rng.standard_normal(2048,dtype=np.float32)
      if extreme_input: x[::256] = 2.0**25
      else:
        tiles[...,4608:4672].view('<u2')[...,0] = 0x2e80
        weights = Tensor(tiles.copy(),device='XDNA').realize()
      a = Tensor(x,device='XDNA')
      scalar = q4k_gemv(a,weights,implementation='scalar').numpy()
      vector = q4k_gemv(a,weights,implementation='vector').numpy()
      self.assertTrue(np.isfinite(scalar).all())
      np.testing.assert_array_equal(vector,scalar)
    # Give output 0 an exact unit weight for the final feature of the first 256-value chunk.
    # A single FP32-only bit there must prevent the shortened BF16 product for that chunk.
    tiles[0,0,4608:4610].view('<u2')[:] = 0x3f80
    tiles[0,0,4672:4674] = 0
    tiles[0,0,7*32] = 1
    tiles[0,0,512+255*16] = 1
    weights = Tensor(tiles.copy(),device='XDNA')
    for value in (np.float32(-1.0078125),np.nextafter(np.float32(1),np.float32(2))):
      x = np.zeros(2048,dtype=np.float32)
      x[255] = value
      self.assertEqual(q4k_gemv(Tensor(x,device='XDNA'),weights).numpy()[0],value)

  def check_direct_gemm_views(self):
    import numpy as np
    from extra.xdna.bf16_bench import metadata, signature, widen
    from tinygrad.device import Buffer, Device
    from tinygrad.helpers import Target
    from tinygrad.renderer import TinyELF
    from tinygrad.renderer.xdna import XDNACompiler
    from tinygrad.renderer.xdna_direct import render_direct_gemm
    from tinygrad.renderer.xdna_gemm import gemm_layout, gemm_output_size, render_gemm
    from tinygrad.runtime.ops_xdna import XDNAProgram
    m,n,k = 3,192,576
    meta = metadata(m,k,n)
    meta['gemm']['tile_k'] = 192
    meta['size'],meta['output_size'] = gemm_layout((m,n,k),2,192)[-1],gemm_output_size((m,n,k))
    dev = Device['XDNA']
    compiler = XDNACompiler()
    lib = compiler.compile_cached(render_direct_gemm(meta))
    program = XDNAProgram(dev,TinyELF(lib,'direct_views',Target('XDNA'),signature(meta)))
    a_bytes,b_bytes,c_bytes = (p['buffer_size'] for p in meta['params'])
    c_offset = a_bytes+32
    shared = Buffer('XDNA',c_offset+c_bytes+28,preallocate=True)
    weights = Buffer('XDNA',b_bytes+48,preallocate=True)
    host = Buffer('CPU',c_bytes+64,preallocate=True)
    b = weights.view(b_bytes,20)
    rng = np.random.default_rng(107)
    for staged in (False,True):
      a = shared.view(a_bytes,14 if staged else 12)
      c = host.view(c_bytes,28) if staged else shared.view(c_bytes,c_offset)
      # Obtain arguments through the same allocator/view mapping used for compiled program calls.
      args = [buf.get_buf('XDNA') for buf in (a,b,c)]
      for _ in range(2):
        shared.host[:] = b'\xa5'*shared.nbytes
        host.host[:] = b'\x3c'*host.nbytes
        weights.host[:] = b'\x79'*weights.nbytes
        aw,bw = [(rng.normal(size=shape).astype(np.float32).view(np.uint32)>>16).astype(np.uint16) for shape in ((m,k),(n,k))]
        a.host[:],b.host[:] = memoryview(aw).cast('B'),memoryview(bw).cast('B')
        before = bytes(shared.as_memoryview())
        with patch.object(dev.raw,'run',wraps=dev.raw.run) as submit: program(*args)
        submit.assert_called_once()
        bos, = submit.call_args.args
        self.assertIs(bos[1],weights.meta)
        if staged:
          self.assertIsNot(bos[0],shared.meta)
          self.assertIsNot(bos[0],bos[2])
          self.assertEqual(submit.call_args.kwargs['views'],[(0,a_bytes),(20,b_bytes),(0,c_bytes)])
          self.assertEqual(bytes(shared.as_memoryview()),before)
        else:
          self.assertEqual(bos,[shared.meta,weights.meta,shared.meta])
          self.assertEqual(submit.call_args.kwargs['views'],[(12,a_bytes),(20,b_bytes),(c_offset,c_bytes)])
        out = bytes(c.as_memoryview())
        np.testing.assert_allclose(np.frombuffer(out,np.float32).reshape(m,n),widen(aw)@widen(bw).T,rtol=3e-4,atol=2e-4)
        self.assertEqual(bytes(weights.as_memoryview()),b'\x79'*20+bw.tobytes()+b'\x79'*28)
        if staged: self.assertEqual(bytes(host.as_memoryview()),b'\x3c'*28+out+b'\x3c'*36)
        else: self.assertEqual(bytes(shared.as_memoryview()),before[:c_offset]+out+before[c_offset+c_bytes:])

    # Compare with ordered scalar BF16 arithmetic on the same core, including horizontal
    # lane groups and K chunks where a single exceptional input must disable the native multiply.
    scalar = XDNAProgram(dev,TinyELF(compiler.compile_cached(render_gemm(meta,native_bf16=False)),'direct_scalar',Target('XDNA'),signature(meta)))
    aw[0,191:196] = [1,0x8000,0x7f80,0x1fff,0x2000]
    bw[27:36,207] = [0x5f7f,0x5f80,0xff80,0x7fc1,0,0x8001,1,0x2000,0x1fff]
    output_bits = []
    for prg in (scalar,program):
      out_words = np.full(m*n,0x7fc0a5a5,np.uint32)
      prg(aw.ctypes.data,bw.ctypes.data,out_words.ctypes.data)
      output_bits.append(out_words)
    nan = np.isnan(output_bits[0].view(np.float32))
    np.testing.assert_array_equal(nan,np.isnan(output_bits[1].view(np.float32)))
    np.testing.assert_array_equal(output_bits[0][~nan],output_bits[1][~nan])

  def check_prefix_matvec(self,channels,lengths):
    import numpy as np
    from extra.xdna.window_bench import kernel_uops
    from tinygrad import Context, Device
    from tinygrad.helpers import Target, ceildiv
    from tinygrad.renderer import TinyELF
    from tinygrad.renderer.xdna import XDNARenderer
    from tinygrad.runtime.ops_xdna import XDNAProgram
    dev = Device['XDNA']
    with patch('extra.xdna.window_bench.CHANNELS',channels): uops = kernel_uops('attention')
    signature = tuple((p.arg.name,p.addrspace,p.dtype,p._shape) for p in uops if p.op is Ops.PARAM)
    renderer = XDNARenderer(Target('XDNA'))
    programs = []
    for enabled in (0,1):
      with Context(XDNA_MATVEC=enabled): src = renderer.render(uops)
      program = XDNAProgram(dev,TinyELF(renderer.compiler.compile_cached(src),'attention',renderer.target,signature))
      self.assertEqual('matvec' in program.meta,bool(enabled))
      programs.append(program)
    rng = np.random.default_rng(37)
    scores,cache = np.empty((9,1024),np.float32),np.empty((2,3,1024,channels),np.float32)
    guard = np.empty(9*channels+8,np.float32)
    out = guard[4:-4].reshape(9,channels)
    addresses = (out.ctypes.data,scores.ctypes.data,cache.ctypes.data)
    for length in lengths:
      scores[:] = rng.standard_normal(scores.shape,dtype=np.float32)/32
      cache[:] = rng.standard_normal(cache.shape,dtype=np.float32)
      scores[:,length:],cache[:,:,length:] = np.nan,np.nan
      if length == 1:
        scores[:3,0] = (-0.,1.,-1.)
        cache[1,0,0,:4].view(np.uint32)[:] = [0x80000000,0,1,0x80000001]
      ref = np.stack([scores[h,:length]@cache[1,h//3,:length] for h in range(9)])
      outputs = []
      for program in programs:
        guard.fill(-999.5)
        with patch.object(dev.raw,'run',wraps=dev.raw.run) as run: program(*addresses,length-1)
        if 'matvec' in program.meta: self.assertEqual(run.call_count,ceildiv(9*ceildiv(channels,32)*ceildiv(length,64),16))
        elif channels == 64: self.assertEqual(run.call_count,36)
        self.assertTrue((guard[:4]==-999.5).all() and (guard[-4:]==-999.5).all())
        np.testing.assert_allclose(out,ref,rtol=3e-4,atol=2e-4,equal_nan=False)
        outputs.append(out.view(np.uint32).copy())
      np.testing.assert_array_equal(*outputs)
    for pos in (-1,1024):
      with self.assertRaisesRegex(ValueError,'position outside'), patch.object(dev.raw,'run',side_effect=AssertionError):
        programs[1](*addresses,pos)

  def check_deep_bf16_tiles(self):
    import numpy as np
    from extra.xdna.bf16_bench import metadata, signature
    from tinygrad.device import Device
    from tinygrad.helpers import Context, Target, ceildiv
    from tinygrad.renderer import TinyELF
    from tinygrad.renderer.xdna import XDNACompiler
    from tinygrad.renderer.xdna_gemm import gemm_layout, gemm_output_size, gemm_packet_count, render_gemm
    from tinygrad.runtime.ops_xdna import XDNAProgram
    m,k,n = 5,576,195  # partial M/N tiles and reductions spanning two DMA submissions
    dev,compiler = Device['XDNA'],XDNACompiler()
    programs = []
    for native,compact,tiles in ((False,False,1),(True,False,1),(True,True,1),(True,True,2)):
      meta = metadata(m,k,n)
      if native:
        meta['gemm']['tile_k'] = 192
        meta['size'] = gemm_layout((m,n,k),2,192)[-1]
      if compact: meta['output_size'] = gemm_output_size((m,n,k))
      if tiles == 2: meta['gemm']['compute_tiles'] = tiles
      lib = compiler.compile_cached(render_gemm(meta,native_bf16=native))
      programs.append(XDNAProgram(dev,TinyELF(lib,'deep_tile',Target('XDNA'),signature(meta))))
    rng = np.random.default_rng(314)
    a,b = (np.empty(shape,np.uint16) for shape in ((m,k),(n,k)))
    for exceptional in (False,True,False):
      for words in (a,b): words[:] = rng.normal(size=words.shape).astype(np.float32).view(np.uint32)>>16
      if exceptional:
        a[1,143:148] = [0,0x8000,1,0x2000,0x5f80]
        b[3:8,150] = [0x7f80,0xff80,0x7fc1,0x8001,0]
        b[35:40,230] = [0,0xff80,0x7f80,0x5f80,0x7fc1]
      results = []
      for program in programs:
        output = np.full(m*n+2,1234.5,np.float32)
        end = program.meta.get('output_size',program.meta['size'])*program.meta['batch']
        guard = bytes(range(64))
        staging = dev.packet_out if 'output_size' in program.meta else dev.batch_out
        staging.write(guard,end)
        with Context(XDNA_BF16_PANELS=int(program is not programs[0])), patch.object(dev.raw,'run',wraps=dev.raw.run) as run:
          program(a.ctypes.data,b.ctypes.data,output[1:-1].ctypes.data)
        self.assertEqual(run.call_count,ceildiv(gemm_packet_count(program.meta['gemm']),program.meta['batch']))
        self.assertEqual(staging.read(len(guard),end),guard)
        np.testing.assert_array_equal(output[[0,-1]],1234.5)
        results.append(output[1:-1])
      scalar = results[0]
      if not exceptional:
        aw,bw = ((words.astype(np.uint32)<<16).view(np.float32) for words in (a,b))
        np.testing.assert_allclose(scalar.reshape(m,n),aw@bw.T,rtol=3e-4,atol=2e-4)
      for deep in results[1:]:
        np.testing.assert_array_equal(np.isnan(scalar),np.isnan(deep))
        mask = ~np.isnan(scalar)
        np.testing.assert_array_equal(scalar.view(np.uint32)[mask],deep.view(np.uint32)[mask])

  def check_bf16(self):
    import numpy as np
    from tinygrad import Tensor, TinyJit
    from tinygrad.runtime.ops_xdna import XDNAProgram
    words = np.arange(65536,dtype=np.uint16)
    values = Tensor(words,device='XDNA').bitcast(dtypes.bfloat16)
    np.testing.assert_array_equal(values.float().numpy().view(np.uint32),words.astype(np.uint32)<<16)
    # Compare narrowing to the CPU renderer, including ties, underflow, overflow,
    # both zero signs, and NaNs whose payload exists only below the BF16 boundary.
    bits = np.array([0,0x80000000,1,0x007fffff,0x00800000,0x3f807fff,0x3f808000,0x3f808001,
                     0x3f818000,0x7f7fffff,0x7f800000,0xff800000,0x7f800001,0x7fc00000,0xff800001],np.uint32)
    expected = Tensor(bits.view(np.float32),device='CPU').cast(dtypes.bfloat16).bitcast(dtypes.uint16).numpy()
    actual = Tensor(bits.view(np.float32),device='XDNA').cast(dtypes.bfloat16).bitcast(dtypes.uint16).numpy()
    np.testing.assert_array_equal(actual,expected)
    rng = np.random.default_rng(77)
    def data(shape):
      bits = rng.normal(size=shape).astype(np.float32).view(np.uint32)
      words = ((bits+0x7fff+((bits>>16)&1))>>16).astype(np.uint16)
      return words,(words.astype(np.uint32)<<16).view(np.float32)
    def tensor(words): return Tensor(words,device='XDNA').bitcast(dtypes.bfloat16).realize()
    seen,original = [],XDNAProgram._gemm
    def counted(program,*args,**kwargs):
      seen.append(program.meta['gemm'].get('input_dtype','float32'))
      return original(program,*args,**kwargs)
    with patch.object(XDNAProgram,'_gemm',counted):
      for m,k,n,at,bt in ((1,576,1536,False,False),(16,576,1536,False,True),(5,2,2000,False,False),
                           (5,129,67,True,True),(5,65,7,False,False)):
        with self.subTest(bf16_shape=(m,k,n),transpose=(at,bt)):
          aw,a = data((m,k))
          bw,b = data((k,n))
          ta,tb = tensor(aw.T.copy()).T if at else tensor(aw),tensor(bw.T.copy()).T if bt else tensor(bw)
          actual = ta.float().matmul(tb.float(),dtype=dtypes.float32).numpy()
          np.testing.assert_allclose(actual,a@b,rtol=3e-4,atol=2e-4,equal_nan=False)
      @TinyJit
      def run(a,b): return a.float().matmul(b.float(),dtype=dtypes.float32).realize()
      for i in range(4):
        aw,a = data((5,129))
        bw,b = data((129,67))
        actual = run(tensor(aw),tensor(bw)).numpy()
        np.testing.assert_allclose(actual,a@b,rtol=3e-4,atol=2e-4,equal_nan=False)
        # Switch payloads before the next replay; every GEMM must reset its tile.
        np.testing.assert_array_equal((Tensor([i],device='XDNA',dtype=dtypes.int32)+1).numpy(),[i+1])
    self.assertEqual(seen,['bfloat16']*9)

  def check_context_cache(self):
    from tinygrad.renderer.xdna import XDNACompiler
    compiler = XDNACompiler()
    kernels = []
    for delta in (3, 17, 29):
      source = ('void tinygrad_kernel(const unsigned char *in, unsigned char *out) {'
                f'for (int i=0; i<16; i++) ((unsigned int *)out)[i] = ((const unsigned int *)in)[i]*2+{delta}; }}')
      lib = compiler.compile_cached(json.dumps(dict(source=source,size=64)))
      nm,npdi,_ = struct.unpack_from('<III',lib,5)
      kernels.append((lib[17+nm:17+nm+npdi],lib[17+nm+npdi:],1))
    with x.XDNA(context_cache=2) as dev:
      inp,out = dev.alloc(4096),dev.alloc(4096)
      saved = {}
      # A/B/A hits, changed inputs, and repeated third-program eviction all use
      # the same argument BOs. Canaries detect DMA beyond the configured packet.
      for step,index in enumerate((0,1,0,2,0,1,2,1,0,1,0)):
        key = kernels[index]
        hit = key in dev.contexts
        dev.load(*key)
        if hit: self.assertIs(dev.active,saved[index])
        elif index in saved: self.assertEqual(saved[index].handle,0)
        saved[index] = dev.active
        self.assertLessEqual(len(dev.contexts),2)
        values = [step*19+i for i in range(16)]
        packet = struct.pack('<16I',*values)+b'\x7b'*(4096-64)
        inp.write(packet)
        out.write(b'\xa5'*4096)
        dev.run([inp,out])
        self.assertEqual(out.read(64),struct.pack('<16I',*(v*2+(3,17,29)[index] for v in values)))
        self.assertEqual(out.read(4096-64,64),b'\xa5'*(4096-64))
        self.assertEqual(inp.read(4096),packet)

  # One test owns the hardware even with -n12. The cases compare against independent
  # NumPy references; context switches and JIT replay use fresh input values.
  def test_numeric_suite(self):
    self.check_context_cache()
    self.check_bf16()
    self.check_deep_bf16_tiles()
    self.check_direct_gemm_views()
    self.check_packed_q4k()
    self.check_packed_q8()
    self.check_gated_delta()
    self.check_pointwise_dma()
    self.check_segmented_row_pack()
    self.check_prefix_matvec(64,(1,20,63,64,65,129,1023,1024,20))
    self.check_prefix_matvec(35,(65,129))
    import numpy as np
    from tinygrad import Tensor, TinyJit
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(7,9)).astype(np.float32), rng.normal(size=(9,5)).astype(np.float32)
    def tensor(v, **kwargs): return Tensor(v,device='XDNA',**kwargs)
    cases = [
      ('pointwise',lambda:tensor(a)*2+1,a*2+1), ('sum',lambda:tensor(a).sum(1),a.sum(1)),
      ('matmul',lambda:tensor(a)@tensor(b),a@b), ('transpose',lambda:tensor(a).T.contiguous(),a.T),
      ('sqrt',lambda:tensor(a*a).sqrt(),np.abs(a)), ('exp',lambda:tensor(a).exp(),np.exp(a)),
      ('softmax',lambda:tensor(a).softmax(),np.exp(a)/np.exp(a).sum(-1,keepdims=True)),
      ('slice_pad',lambda:tensor(a)[:,1::2].pad(((1,2),(2,1))),np.pad(a[:,1::2],((1,2),(2,1)))),
    ]
    for name,fn,reference in cases:
      with self.subTest(name=name): np.testing.assert_allclose(fn().numpy(),reference,rtol=2e-4,atol=2e-5)
    big = rng.normal(size=100003).astype(np.float32)
    np.testing.assert_allclose((tensor(big)*2+1).numpy(),big*2+1,rtol=1e-5,atol=2e-7)
    rows = rng.normal(size=(2003,9)).astype(np.float32)
    np.testing.assert_allclose(tensor(rows).sum(1).numpy(),rows.sum(1),rtol=2e-4,atol=2e-5)
    for dt in (dtypes.int8,dtypes.uint8,dtypes.int16,dtypes.uint16,dtypes.int32,dtypes.uint32,dtypes.int64,dtypes.uint64,
               dtypes.float16,dtypes.bfloat16):
      with self.subTest(dtype=dt):
        np.testing.assert_array_equal((tensor([1,2,3],dtype=dt)**2+3).float().numpy(),[4,7,12])
    # Existing float decomposition flushes half subnormals; round-trip through real storage.
    half = tensor([2**-24,-2**-24,2**-14,1]).half().contiguous().realize()
    np.testing.assert_array_equal(half.float().numpy(),[0,0,2**-14,1])
    wide = np.array([2**40+3,-2**41+7,2**43-1],dtype=np.int64)
    np.testing.assert_array_equal((tensor(wide)*13+5).numpy(),wide*13+5)
    for dt in (dtypes.int32,dtypes.int64):
      boundary = tensor([dt.max,dt.min,0],dtype=dt)
      np.testing.assert_array_equal(((boundary+1)<boundary).numpy(),[True,False,False])
    conversions = np.array([-2**40,2**40,16777215,-1.75,0.9,-0.9,0],dtype=np.float32)
    np.testing.assert_array_equal(tensor(conversions).cast(dtypes.int64).numpy(),conversions.astype(np.int64))
    unsigned = np.array([2**63,2**60,0.9],dtype=np.float32)
    np.testing.assert_array_equal(tensor(unsigned).cast(dtypes.uint64).numpy(),unsigned.astype(np.uint64))
    fractional = np.array([-np.inf,-2**24,-1.75,-0.9,-0.,0.,0.9,1.75,2**24,np.inf,np.nan],dtype=np.float32)
    np.testing.assert_array_equal(tensor(fractional).trunc().numpy(),np.trunc(fractional))
    # Fixed key/counter isolates the random kernel from per-device RNG state.
    key, counter = [123,456], [7,0]
    npu_random = Tensor.random_bits(tensor(key,dtype=dtypes.uint32),tensor(counter,dtype=dtypes.uint32),33).numpy()
    cpu_random = Tensor.random_bits(Tensor(key,device='CPU',dtype=dtypes.uint32),Tensor(counter,device='CPU',dtype=dtypes.uint32),33).numpy()
    np.testing.assert_array_equal(npu_random,cpu_random)
    q, k, v = a, a+0.25, a-0.5
    scores = q@k.T/3
    attention = np.exp(scores-scores.max(-1,keepdims=True))
    attention = attention/attention.sum(-1,keepdims=True)
    np.testing.assert_allclose(tensor(q).scaled_dot_product_attention(tensor(k),tensor(v)).numpy(),attention@v,rtol=5e-4,atol=2e-5)
    @TinyJit
    def f(v): return (v*v+2).realize()
    for i in range(5): np.testing.assert_allclose(f(tensor(a+i)).numpy(),(a+i)**2+2,rtol=1e-5)
    v = tensor(a)
    np.testing.assert_allclose((v*v).sum().gradient(v)[0].numpy(),2*a,rtol=1e-5)
    v.assign(v+1).realize()
    np.testing.assert_allclose(v.numpy(),a+1,rtol=1e-5)
    # Run the same matrix shape after many unrelated kernels to check reconfiguration.
    np.testing.assert_allclose((tensor(a+1)@tensor(b)).numpy(),(a+1)@b,rtol=2e-4,atol=2e-5)
    # Stream model-sized projections and uneven tails through bounded packets.
    from tinygrad.device import Device
    from tinygrad.runtime.ops_xdna import XDNAProgram
    raw = Device['XDNA'].raw
    original_gemm = XDNAProgram._gemm
    for m,k,n,at,bt in [(1,576,1536,False,False),(16,576,1536,False,False),
                         (5,2,2000,False,False),
                         (5,129,67,False,True),(5,129,67,True,False),(5,129,67,True,True)]:
      with self.subTest(shape=(m,k,n),transpose=(at,bt)):
        a,b = rng.normal(size=(m,k)).astype(np.float32),rng.normal(size=(k,n)).astype(np.float32)
        ta = (tensor(a.T.copy()).T if at else tensor(a)).realize()
        tb = (tensor(b.T.copy()).T if bt else tensor(b)).realize()
        submissions = []
        def counted_gemm(program,*args):
          with patch.object(raw,'run',wraps=raw.run) as run: ret = original_gemm(program,*args)
          submissions.append(run.call_count)
          return ret
        with patch.object(XDNAProgram,'_gemm',counted_gemm):
          actual = (ta@tb).numpy()
        packets = ((m+3)//4)*((n+31)//32)*((k+63)//64)
        self.assertEqual(submissions,[(packets+MAX_GEMM_BATCH-1)//MAX_GEMM_BATCH])
        np.testing.assert_allclose(actual,a@b,rtol=3e-4,atol=2e-4)
    @TinyJit
    def mm(a,b): return (a@b).realize()
    for i in range(4):
      a,b = rng.normal(size=(5,129)).astype(np.float32),rng.normal(size=(129,67)).astype(np.float32)
      np.testing.assert_allclose(mm(tensor(a),tensor(b)).numpy(),a@b,rtol=3e-4,atol=2e-4)
      # Force another PDI before replay; each output tile must reset its partial sum.
      np.testing.assert_allclose((tensor(a)+i).numpy(),a+i,rtol=1e-5,atol=1e-6)
    # CPU-origin buffers map into XDNA and outlive driver teardown during GC.
    # A separate process detects dangling timeline mappings at interpreter exit.
    result = subprocess.run([sys.executable,'-c',
      'import numpy as np; from tinygrad import Tensor; '
      'a=Tensor(np.ones((1,129),np.float32)); b=Tensor(np.ones((129,67),np.float32)); '
      'np.testing.assert_array_equal((a@b).numpy(),np.full((1,67),129,np.float32))'],
      env={**os.environ,'DEV':'XDNA','PYTHONFAULTHANDLER':'1'},capture_output=True,text=True,timeout=60)
    self.assertEqual(result.returncode,0,result.stdout+result.stderr)
    from tinygrad import nn
    table = rng.normal(size=(257,513)).astype(np.float32)
    table.view(np.uint32)[0,:6] = [0x80000000,0x7fc00001,0x7f800000,0xff800000,1,0]
    embedding = nn.Embedding(257,513)
    embedding.weight.replace(tensor(table)).realize()
    indices = np.array([-1,0,256,257,3,3,2**31-1],dtype=np.int32)
    reference = np.zeros((7,513),dtype=np.float32)
    valid = (indices >= 0)&(indices < 257)
    reference[valid] = table[indices[valid]]
    np.testing.assert_array_equal(embedding(tensor(indices)).numpy().view(np.uint32),reference.view(np.uint32))
    @TinyJit
    def lookup(ids): return embedding(ids).realize()
    for i in (-1,0,256,17):
      actual = lookup(tensor([i],dtype=dtypes.int32)).numpy()
      expected = table[i:i+1] if i >= 0 else np.zeros((1,513),np.float32)
      np.testing.assert_array_equal(actual.view(np.uint32),expected.view(np.uint32))
    from examples.xdna import transformer
    transformer()
    transformer(max_context=1024,prefill=17)
    transformer(max_context=1024,prefill=17,kv_dtype='float32')
    # Dense, nonzero history and an uneven length exercise every KV position.
    q = rng.normal(size=(1,9,17,64)).astype(np.float32)
    k,v = (rng.normal(size=(1,3,1009,64)).astype(np.float16) for _ in range(2))
    scores = q @ np.repeat(k.astype(np.float32),3,axis=1).transpose(0,1,3,2) / np.float32(8)
    mask = np.where(np.arange(1009)[None,:] <= np.arange(17)[:,None]+992,0.,-np.inf).astype(np.float32)
    scores += mask
    probs = np.exp(scores-scores.max(axis=-1,keepdims=True))
    expected = probs/probs.sum(axis=-1,keepdims=True) @ np.repeat(v.astype(np.float32),3,axis=1)
    for kv_dtype in (np.float16,np.float32):
      actual = tensor(q).scaled_dot_product_attention(tensor(k.astype(kv_dtype)),tensor(v.astype(kv_dtype)),
                                                     attn_mask=tensor(mask),enable_gqa=True).numpy()
      np.testing.assert_allclose(actual,expected,rtol=3e-4,atol=3e-4)
    maps = pathlib.Path('/proc/self/maps').read_text().lower()
    self.assertNotIn('libxrt', maps)
    self.assertNotIn('libhrx', maps)

if __name__ == '__main__': unittest.main()
