import copy, ctypes, unittest
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.runtime.ops_xdna import pack_rectangle, unpack_kernel
from tinygrad.renderer.xdna_gemm import gemm_layout, match_gemm
from tinygrad.uop.ops import Ops, UOp
from test.device.xdna import test_xdna

def matrix_uops(m=5, n=67, k=129, transpose_a=False, transpose_b=False, seed=0., bias=False):
  c,a,b = [UOp.param(i,dtypes.float32,(size,)) for i,size in enumerate((m*n,m*k,k*n))]
  acc = UOp.param(3,dtypes.float32,(1,),addrspace=AddrSpace.REG).replace(op=Ops.BUFFER)
  mr,nr,kr = [UOp.range(size,i,dtype=dtypes.int32) if size > 1 else UOp.const(0,dtypes.int32)
              for i,size in enumerate((m,n,k))]
  outers = [r for r in (mr,nr) if r.op is Ops.RANGE]
  init = acc.index(0).store(seed)
  al = a.index(kr*m+mr if transpose_a else mr*k+kr).load()
  bl = b.index(nr*k+kr if transpose_b else kr*n+nr).load()
  read = acc.after(init,kr).index(0).load()
  update = acc.index(0).store(read+al*bl)
  end = update.end(kr)
  result = acc.after(end).index(0).load()
  output = c.index(mr*n+nr).store(result+1 if bias else result)
  return [c,a,b,acc,*outers,init,kr,al,bl,read,update,end,result,output,*[output.end(r) for r in reversed(outers)]]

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

if __name__ == '__main__': unittest.main()
