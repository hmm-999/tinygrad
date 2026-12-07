import copy, ctypes, unittest
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.runtime.ops_xdna import pack_rectangle, unpack_kernel
from tinygrad.renderer.xdna import affine_tiles
from tinygrad.renderer.xdna_gemm import gemm_layout, match_gemm, reduction_tiles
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

  def test_tile_memory_bound(self):
    for shape in ((1,1,1),(1,1536,576),(16,1536,576),(5,67,129),(100000,100000,100000)):
      tm,tn,tk,aoff,boff,size = gemm_layout(shape)
      self.assertLessEqual(aoff+tm*tk*4,boff)
      self.assertLessEqual(boff+tk*tn*4,size)
      self.assertLessEqual(size,16384)
      self.assertEqual(size%64,0)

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
