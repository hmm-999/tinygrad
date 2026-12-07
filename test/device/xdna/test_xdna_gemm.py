import copy, ctypes, struct, unittest
from types import SimpleNamespace
from unittest.mock import patch
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.runtime.ops_xdna import XDNAProgram, pack_rectangle, strided_storage_view, unpack_kernel
from tinygrad.renderer.xdna import affine_tiles
from tinygrad.renderer.xdna_gemm import gemm_layout, gemm_packet_count, match_gemm, reduction_tiles
from tinygrad.uop.ops import Ops, UOp
from test.device.xdna import test_xdna

def matrix_uops(m=5, n=67, k=129, transpose_a=False, transpose_b=False, seed=0., bias=False, split_k=0):
  c,a,b = [UOp.param(i,dtypes.float32,(size,)) for i,size in enumerate((m*n,m*k,k*n))]
  acc = UOp.param(3,dtypes.float32,(1,),addrspace=AddrSpace.REG).replace(op=Ops.BUFFER)
  mr,nr,kr = [UOp.range(size,i,dtype=dtypes.int32) if size > 1 else UOp.const(0,dtypes.int32)
              for i,size in enumerate((m,n,k))]
  outers = [r for r in (mr,nr) if r.op is Ops.RANGE]
  reds = [UOp.range(k//split_k,2,dtype=dtypes.int32),UOp.range(split_k,3,dtype=dtypes.int32)] if split_k else [kr]
  if split_k: kr = reds[0]*split_k+reds[1]
  init = acc.index(0).store(seed)
  ai = mr*split_k+reds[0]*m*split_k+reds[1] if split_k else kr*m+mr if transpose_a else mr*k+kr
  al = a.index(ai).load()
  bl = b.index(nr*k+kr if transpose_b else kr*n+nr).load()
  read = acc.after(init,*reds).index(0).load()
  update = acc.index(0).store(read+al*bl)
  ends = [update.end(r) for r in reversed(reds)]
  result = acc.after(*ends).index(0).load()
  output = c.index(mr*n+nr).store(result+1 if bias else result)
  return [c,a,b,acc,*outers,init,*reds,al.src[0],bl.src[0],al,bl,read,update,*ends,result,output.src[0],output,
          *[output.end(r) for r in reversed(outers)]]

class TestXDNAGemm(unittest.TestCase):
  def test_recognizes_matrix_layouts(self):
    for m,n,k in ((5,67,129),(1,1536,576),(16,1536,576),(17,1,257)):
      for at,bt in ((False,False),(True,False),(False,True),(True,True)):
        with self.subTest(shape=(m,n,k),transpose=(at,bt)):
          meta = match_gemm(matrix_uops(m,n,k,at,bt))
          self.assertIsNotNone(meta)
          self.assertEqual(meta['gemm']['shape'],[m,n,k])
          self.assertEqual(meta['gemm']['roles'],[1,2,0])
          self.assertLessEqual(meta['size'],16384)
          self.assertEqual(unpack_kernel(test_xdna.TestXDNACompilerContract.executable(meta))[0],meta)

  def test_rejects_other_reductions(self):
    self.assertIsNone(match_gemm(matrix_uops(seed=1.)))
    self.assertIsNone(match_gemm(matrix_uops(bias=True)))
    uops = matrix_uops()
    update = next(u for u in uops if u.op is Ops.STORE and u.src[1].op is Ops.ADD)
    changed = update.replace(src=(update.src[0],update.src[1].replace(op=Ops.MAX)))
    self.assertIsNone(match_gemm([changed if u is update else u for u in uops]))
    # Reading the accumulator outside the reduction changes its meaning.
    read = update.src[1].src[0]
    moved = [u for u in uops if u is not read]
    moved.insert(next(i for i,u in enumerate(moved) if u.op is Ops.RANGE),read)
    self.assertIsNone(match_gemm(moved))
    self.assertIsNone(match_gemm(uops+[uops[-2]]))

  def test_metadata_rejects_invalid_storage(self):
    meta = match_gemm(matrix_uops())
    changes = [('roles',[1,1,0]),('shape',[True,67,129]),('shape',[5,67,0]),('bases',[-1,0]),
               ('bases',[0,1]),('strides',[[129,1],[1000000,1]])]
    for key,value in changes:
      with self.subTest(key=key,value=value):
        bad = copy.deepcopy(meta)
        bad['gemm'][key] = value
        with self.assertRaises(ValueError): unpack_kernel(test_xdna.TestXDNACompilerContract.executable(bad))
    for change in ({'buffer_size':4},{'write':False},{'scalar':True}):
      bad = copy.deepcopy(meta)
      bad['params'][0].update(change)
      with self.assertRaises(ValueError): unpack_kernel(test_xdna.TestXDNACompilerContract.executable(bad))
    with self.assertRaises(ValueError): unpack_kernel(test_xdna.TestXDNACompilerContract.executable({**meta,'size':meta['size']+64}))
    for batch in (True,False,0,-1,17,1.5):
      with self.subTest(batch=batch):
        with self.assertRaises(ValueError): unpack_kernel(test_xdna.TestXDNACompilerContract.executable({**meta,'batch':batch}))
    for batch in (1,16):
      valid = {**meta,'batch':batch}
      self.assertEqual(unpack_kernel(test_xdna.TestXDNACompilerContract.executable(valid))[0],valid)

  def test_packet_count_includes_split_reduction_tails(self):
    self.assertEqual(gemm_packet_count(match_gemm(matrix_uops(5,67,129))['gemm']),18)
    # Five 27-element reduction segments each require their own packet, even
    # though a flattened 135-element reduction would fit in three packets.
    self.assertEqual(gemm_packet_count(match_gemm(matrix_uops(5,67,135,transpose_b=True,split_k=27))['gemm']),30)

  def _check_batched_runtime(self, split_k=0):
    import numpy as np
    m,n,k = 5,67,135 if split_k else 129
    base = match_gemm(matrix_uops(m,n,k,transpose_b=bool(split_k),split_k=split_k))
    tm,tn,tk,aoff,boff,size = gemm_layout(base['gemm']['shape'])
    depths = [27]*5 if split_k else [64,64,1]
    expected_headers = [(rows,cols,depth,int(i == 0)) for rows in (4,1) for cols in (32,32,3) for i,depth in enumerate(depths)]
    class Packet:
      def __init__(self,size): self.data,self.writes = bytearray(b'\xa5'*size),0
      def write(self,data,offset=0):
        if not 0 <= offset <= len(self.data)-len(data): raise AssertionError('packet write outside allocation')
        self.data[offset:offset+len(data)] = data
        self.writes += 1
      def read(self,size,offset=0):
        if not 0 <= offset <= len(self.data)-size: raise AssertionError('packet read outside allocation')
        return bytes(self.data[offset:offset+size])
    for batch in (1,16):
      with self.subTest(batch=batch,split_k=split_k):
        meta = {**base,'batch':batch}
        dev = SimpleNamespace(packet_in=Packet(size),packet_out=Packet(size),batch_in=Packet(16*size),batch_out=Packet(16*size))
        selected = [dev.packet_in,dev.packet_out] if batch == 1 else [dev.batch_in,dev.batch_out]
        acc = np.full((tm,tn),np.nan,dtype=np.float32)
        headers,calls = [],[]
        def run(buffers,timeout_ms):
          self.assertEqual(buffers,selected)
          self.assertEqual(timeout_ms,1234)
          calls.append(len(headers))
          incoming = buffers[0].read(batch*size)
          outgoing = bytearray(batch*size)
          for packet in range(batch):
            at = packet*size
            header = struct.unpack_from('<4I',incoming,at)
            headers.append(header)
            rows,cols,depth,reset = header
            if header == (0,0,0,0): continue
            self.assertTrue(0 < rows <= tm and 0 < cols <= tn and 0 < depth <= tk and reset in (0,1))
            if reset: acc.fill(0)
            a = np.frombuffer(incoming,dtype=np.float32,count=tm*tk,offset=at+aoff).reshape(tm,tk)
            b = np.frombuffer(incoming,dtype=np.float32,count=tk*tn,offset=at+boff).reshape(tk,tn)
            for depth_index in range(depth): acc[:rows,:cols] += a[:rows,depth_index,None]*b[None,depth_index,:cols]
            result = np.frombuffer(outgoing,dtype=np.float32,count=tm*tn,offset=at).reshape(tm,tn)
            result[:rows,:cols] = acc[:rows,:cols]
          buffers[1].write(outgoing)
        dev.raw = SimpleNamespace(run=run)
        program = SimpleNamespace(meta=meta,dev=dev)
        rng = np.random.default_rng(37)
        for iteration in range(2):
          # Fractional values make reordered partial sums visible; the reference
          # reduces the full logical matrices in K order, independently of tiles.
          a = rng.normal(size=(m,k)).astype(np.float32)
          b = rng.normal(size=(k,n)).astype(np.float32)
          a[-1,:] = 0
          a[-1,[0,64,128]] = [2**24,iteration+1,-2**24]
          b[:,-1] = 1  # Cancellation across K packets makes the reduction order observable.
          astorage = a.reshape(m,k//split_k,split_k).transpose(1,0,2).copy() if split_k else a.copy()
          bstorage = b.T.copy() if split_k else b.copy()
          reference = np.zeros((m,n),dtype=np.float32)
          for depth_index in range(k): reference += a[:,depth_index,None]*b[None,depth_index,:]
          guarded = np.full(m*n+8,0x7fc12345,dtype=np.uint32)
          before = len(headers)
          elapsed = XDNAProgram._gemm(program,(guarded.ctypes.data+16,astorage.ctypes.data,bstorage.ctypes.data),True,1234)
          self.assertGreaterEqual(elapsed,0)
          actual_headers = headers[before:]
          padded = ((len(expected_headers)+batch-1)//batch)*batch
          self.assertEqual(actual_headers,expected_headers+[(0,0,0,0)]*(padded-len(expected_headers)))
          self.assertEqual(len(calls),(iteration+1)*((len(expected_headers)+batch-1)//batch))
          np.testing.assert_array_equal(guarded[:4],0x7fc12345)
          np.testing.assert_array_equal(guarded[-4:],0x7fc12345)
          np.testing.assert_array_equal(guarded[4:-4].view(np.float32).reshape(m,n),reference)
        unused = [dev.batch_in,dev.batch_out] if batch == 1 else [dev.packet_in,dev.packet_out]
        self.assertEqual([p.writes for p in unused],[0,0])

  def test_batch_boundaries_preserve_partial_sums_and_reset(self): self._check_batched_runtime()

  def test_batched_split_reduction_preserves_storage_order(self): self._check_batched_runtime(split_k=27)

  def test_packet_packing_preserves_bits_and_padding(self):
    # Include negative zero and NaN payloads; staging must never convert floats.
    bits = [0x80000000,0x7fc00001,0x7f800000,0xff800000,0,0x3f800000]*12
    source = (ctypes.c_uint32*len(bits))(*bits)
    for rs,cs in ((7,1),(1,7),(13,2),(0,1),(1,0)):
      packet = bytearray(b'\xa5'*128)
      pack_rectangle(packet,16,ctypes.addressof(source)+4,3,4,rs,cs,6)
      expected = bytearray(b'\xa5'*128)
      for r in range(3):
        for c in range(4): expected[16+4*(r*6+c):20+4*(r*6+c)] = bits[1+r*rs+c*cs].to_bytes(4,'little')
      self.assertEqual(packet,expected)

  def test_rectangle_views_preserve_bits_gaps_and_bounds(self):
    bits = (0x80000000,0x7fc00001,0x7fa12345,0x7f800000,0xff800000,1,0,0x3f800000)
    shapes = ((1,7,37,1,11),(3,5,5,1,5),(4,3,3,1,6),(5,7,19,1,11),(5,7,1,13,11),
              (5,7,23,3,11),(5,7,0,1,11),(5,7,1,0,11),(5,7,4,0,11),(5,7,0,0,11),
              (5,7,0,3,11),(3,1,2,0,4),(1,1,0,0,1),(1,1,2,64,1))
    for rows,cols,rs,cs,pitch in shapes:
      with self.subTest(shape=(rows,cols,rs,cs,pitch)):
        span = (rows-1)*rs+(cols-1)*cs+1
        payload = b''.join(bits[i%len(bits)].to_bytes(4,'little') for i in range(span))
        source_bytes = b'\xa5'*3+payload+b'\xa5'*7
        source = (ctypes.c_ubyte*len(source_bytes)).from_buffer_copy(source_bytes)
        address = ctypes.addressof(source)+3
        # Both source and destination are unaligned, and the last row has no
        # trailing pitch allocation: borrowing a full extra row would overrun it.
        offset = 13
        packet = bytearray(b'\x5a'*(offset+((rows-1)*pitch+cols)*4+7))
        expected = packet.copy()
        for r in range(rows):
          for c in range(cols):
            start = offset+(r*pitch+c)*4
            expected[start:start+4] = payload[(r*rs+c*cs)*4:(r*rs+c*cs+1)*4]
        def checked_view(addr,count,itemsize,step):
          self.assertGreaterEqual(addr,address)
          self.assertLessEqual(addr+((count-1)*step+1)*itemsize,address+len(payload))
          return strided_storage_view(addr,count,itemsize,step)
        with patch('tinygrad.runtime.ops_xdna.strided_storage_view',side_effect=checked_view):
          pack_rectangle(packet,offset,address,rows,cols,rs,cs,pitch)
        self.assertEqual(packet,expected)
        self.assertEqual(bytes(source),source_bytes)

  def test_rectangle_empty_and_invalid_storage(self):
    packet = bytearray(b'\xa5'*16)
    for rows,cols in ((0,0),(0,4),(4,0)):
      pack_rectangle(packet,0,0,rows,cols,1,1,4)
      self.assertEqual(packet,b'\xa5'*16)
    for offset,rows,cols,rs,cs,pitch in ((-1,1,1,1,1,1),(0,-1,1,1,1,1),(0,1,-1,1,1,1),
                                      (0,1,1,-1,1,1),(0,1,1,1,-1,1),(0,1,2,1,1,1),(13,1,1,1,1,1)):
      with self.subTest(layout=(offset,rows,cols,rs,cs,pitch)):
        with self.assertRaises(ValueError): pack_rectangle(packet,offset,0,rows,cols,rs,cs,pitch)
        self.assertEqual(packet,b'\xa5'*16)

  def test_tile_memory_bound(self):
    for shape in ((1,1,1),(1,1536,576),(16,1536,576),(5,67,129),(5,2000,2),(4,25,2),(100000,100000,100000)):
      tm,tn,tk,aoff,boff,size = gemm_layout(shape)
      self.assertLessEqual(aoff+tm*tk*4,boff)
      self.assertLessEqual(boff+tk*tn*4,size)
      self.assertLessEqual(tm*tn*4,size)
      self.assertLessEqual(size,16384)
      self.assertEqual(size%64,0)

  def test_small_k_packet_reserves_complete_output(self):
    # With K=2 the output tile can exceed the input packet. This shape is large
    # enough for the streaming GEMM path, whose FIFO must hold both directions.
    meta = match_gemm(matrix_uops(5,2000,2))
    self.assertIsNotNone(meta)
    self.assertEqual(unpack_kernel(test_xdna.TestXDNACompilerContract.executable(meta))[0],meta)
    tm,tn,tk,aoff,boff,size = gemm_layout(meta['gemm']['shape'])
    self.assertGreater(tm*tn*4,boff+tk*tn*4)
    self.assertLessEqual(tm*tn*4,size)
    self.assertEqual(gemm_packet_count(meta['gemm']),126)

  def test_split_reduction_preserves_address_order(self):
    meta = match_gemm(matrix_uops(4,576,576,transpose_b=True,split_k=64))
    self.assertEqual(meta['gemm']['k_axes'],[[9,256,64],[64,1,1]])
    self.assertEqual(unpack_kernel(test_xdna.TestXDNACompilerContract.executable(meta))[0],meta)
    # Use a chunk size that does not divide the inner axis to exercise both tails
    # and the jump between heads in the original transposed activation storage.
    offsets, resets = [], []
    for a,b,depth,reset in reduction_tiles(meta['gemm'],23):
      resets.append(reset)
      offsets += [(a+i,b+i) for i in range(depth)]
    self.assertEqual(offsets,[(h*256+d,h*64+d) for h in range(9) for d in range(64)])
    self.assertEqual(resets,[True]+[False]*26)
    for axes in ([],[[9,256,64],[63,1,1]],[[9,99999,64],[64,1,1]],[[9,256,64],[64,2,1]],[[True,256,64],[576,1,1]]):
      bad = copy.deepcopy(meta)
      bad['gemm']['k_axes'] = axes
      with self.assertRaises(ValueError): unpack_kernel(test_xdna.TestXDNACompilerContract.executable(bad))

  def test_generic_nested_accumulator_and_shared_heads(self):
    self.assertGreater(affine_tiles(matrix_uops(2003,3,9))[2],1)
    r,j = UOp.range(9,0,dtype=dtypes.int32),UOp.range(256,1,dtype=dtypes.int32)
    out,inp = UOp.param(0,dtypes.float32,(2304,)),UOp.param(1,dtypes.float16,(6144,))
    oi,ii = out.index(r*256+j),inp.index((r//3)*1024+j)
    store = oi.store(ii.load().cast(dtypes.float32))
    _,_,_,windows = affine_tiles([out,inp,r,j,oi,ii,store,store.end(j),store.end(r)])
    self.assertEqual(windows[inp],(0,0,4608))
    self.assertEqual(windows[out],(0,1024,1024))

  def test_conditional_or_empty_nested_init_is_rejected(self):
    uops = matrix_uops(2003,3,9)
    init = next(u for u in uops if u.op is Ops.STORE)
    at = uops.index(init)
    conditional = uops[:at]+[UOp(Ops.IF,src=(UOp.const(True),)),init,UOp(Ops.ENDIF)]+uops[at+1:]
    with self.assertRaises(NotImplementedError): affine_tiles(conditional)
    inner = [u for u in uops if u.op is Ops.RANGE][1]
    empty = inner.replace(src=(UOp.const(0,dtypes.int32),))
    with self.assertRaises(NotImplementedError): affine_tiles([u.substitute({inner:empty}) for u in uops])

if __name__ == '__main__': unittest.main()
