import copy, ctypes, json, os, pathlib, shutil, struct, subprocess, tempfile, unittest
from unittest.mock import patch
import numpy as np
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.renderer.xdna_gemm import bf16_native_guard_source, gemm_input_itemsize, gemm_layout, gemm_output_size, gemm_packet_count
from tinygrad.renderer.xdna_gemm import match_gemm, render_gemm, validate_gemm
from tinygrad.uop.ops import Ops, UOp

def bf16_matrix_uops(m=5,n=67,k=129,transpose_a=False,transpose_b=False,split_k=0,
                     input_dtypes=(dtypes.bfloat16,dtypes.bfloat16),cast_before=True,output_dtype=dtypes.float32):
  c = UOp.param(0,output_dtype,(m*n,))
  a,b = [UOp.param(i+1,dtype,(size,)) for i,(dtype,size) in enumerate(zip(input_dtypes,(m*k,k*n)))]
  acc = UOp.param(3,dtypes.float32,(1,),addrspace=AddrSpace.REG).replace(op=Ops.BUFFER)
  mr,nr,kr = [UOp.range(size,i,dtype=dtypes.int32) if size > 1 else UOp.const(0,dtypes.int32) for i,size in enumerate((m,n,k))]
  outers = [r for r in (mr,nr) if r.op is Ops.RANGE]
  reds = [UOp.range(k//split_k,2,dtype=dtypes.int32),UOp.range(split_k,3,dtype=dtypes.int32)] if split_k else [kr]
  if split_k: kr = reds[0]*split_k+reds[1]
  ai = mr*split_k+reds[0]*m*split_k+reds[1] if split_k else kr*m+mr if transpose_a else mr*k+kr
  al,bl = a.index(ai).load(),b.index(nr*k+kr if transpose_b else kr*n+nr).load()
  af,bf = al.cast(dtypes.float32),bl.cast(dtypes.float32)
  product = af*bf if cast_before else (al*bl).cast(dtypes.float32)
  init = acc.index(0).store(0.)
  read = acc.after(init,*reds).index(0).load()
  update = acc.index(0).store(read+product)
  ends = [update.end(r) for r in reversed(reds)]
  result = acc.after(*ends).index(0).load()
  output = c.index(mr*n+nr).store(result.cast(output_dtype))
  return [c,a,b,acc,*outers,init,*reds,al.src[0],bl.src[0],al,bl,af,bf,product,read,update,*ends,result,output.src[0],output,
          *[output.end(r) for r in reversed(outers)]]

class TestXDNABF16Gemm(unittest.TestCase):
  def test_native_guard_boundaries_and_inactive_padding(self):
    compiler = os.environ.get('CC') or shutil.which('clang') or shutil.which('cc')
    if compiler is None: self.skipTest('host C++ compiler unavailable')
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      source = bf16_native_guard_source(32,64)+'''extern "C" int check(const unsigned short *a, const unsigned short *b,
                                                                  const unsigned int *header) {
  return tg_bf16_native_ok(a,b,header);
}
'''
      (root/'guard.cpp').write_text(source)
      subprocess.run([compiler,'-O2','-shared','-fPIC','-nostdlib','-ffreestanding','-fno-builtin',
                      str(root/'guard.cpp'),'-o',str(root/'guard.so')],check=True,capture_output=True)
      check = ctypes.CDLL(str(root/'guard.so')).check
      check.argtypes,check.restype = [ctypes.c_void_p]*3,ctypes.c_int
      a,b = (ctypes.c_uint16*256)(*([0x7fc1]*256)),(ctypes.c_uint16*2048)()
      header = (ctypes.c_uint32*4)(2,32,3,1)
      allowed = (0x2000,0x5f7f,0xa000,0xdf7f,0x3f80,0xbf80)
      for row in range(2):
        for k in range(3): a[row*64+k] = allowed[row*3+k]
      for k in range(3):
        for col in range(32): b[k*32+col] = allowed[(k*32+col)%len(allowed)]
      # Inactive rows/depth contain NaNs/zeros; they must not disable native math.
      self.assertEqual(check(a,b,header),1)
      for values,at in ((a,66),(b,95)):
        original = values[at]
        for bits in (0,0x8000,1,0x007f,0x0080,0x1fff,0x9fff,0x5f80,0xdf80,0x7f7f,0x7f80,0x7fc1,0xffff):
          with self.subTest(array='a' if values is a else 'b',bits=hex(bits)):
            values[at] = bits
            self.assertEqual(check(a,b,header),0)
        values[at] = original
        self.assertEqual(check(a,b,header),1)
      header[1] = 31
      self.assertEqual(check(None,None,header),0)  # partial columns return before reading data
      self.assertEqual(check(None,None,(ctypes.c_uint32*4)()),0)

  def test_typed_inputs_cast_before_float32_multiply(self):
    for m,n,k in ((5,67,129),(1,1536,576),(17,1,257)):
      for at,bt in ((False,False),(True,False),(False,True),(True,True)):
        with self.subTest(shape=(m,n,k),transpose=(at,bt)):
          meta = match_gemm(bf16_matrix_uops(m,n,k,at,bt))
          self.assertIsNotNone(meta)
          self.assertEqual(meta['gemm']['input_dtype'],'bfloat16')
          self.assertEqual(meta['gemm']['roles'],[1,2,0])
          self.assertEqual([p['buffer_size'] for p in meta['params']],[m*n*4,m*k*2,k*n*2])
          self.assertEqual(meta['size'],gemm_layout((m,n,k),2,meta['gemm'].get('tile_k',64))[-1])
          validate_gemm(meta)
    split = match_gemm(bf16_matrix_uops(5,67,135,transpose_b=True,split_k=27))
    self.assertEqual(gemm_packet_count(split['gemm']),30)
    self.assertEqual(gemm_packet_count({**split['gemm'],'compute_tiles':2}),40)
    self.assertEqual(split['gemm']['k_axes'],[[5,135,27],[27,1,1]])

  def test_decode_tiles_keep_legacy_packets_compatible(self):
    meta = match_gemm(bf16_matrix_uops(2,1536,576,transpose_b=True))
    g = meta['gemm']
    self.assertEqual(g['tile_k'],192)
    self.assertEqual(gemm_packet_count(g),144)
    self.assertLessEqual(meta['size'],16384)
    self.assertEqual(meta['output_size'],256)
    self.assertEqual(g['compute_tiles'],2)
    for bad in (True,1,3,2.0):
      with self.subTest(tiles=bad), self.assertRaises(ValueError): validate_gemm({**meta,'gemm':{**g,'compute_tiles':bad}})
    with self.assertRaises(ValueError): validate_gemm({**meta,'batch':3})
    with self.assertRaises(ValueError): validate_gemm({k:v for k,v in meta.items() if k != 'output_size'})
    del g['compute_tiles']
    for size in (True,0,64,257,meta['size']):
      with self.subTest(output_size=size), self.assertRaises(ValueError): validate_gemm({**meta,'output_size':size})
    del meta['output_size']
    validate_gemm(meta)  # older deep-tile binaries used the input size in both directions
    del g['tile_k']
    with self.assertRaises(ValueError): validate_gemm(meta)  # old layout with new size
    meta['size'] = gemm_layout(g['shape'],2)[-1]
    validate_gemm(meta)
    self.assertEqual(gemm_packet_count(g),432)
    for depth in (True,128,1024):
      g['tile_k'] = depth
      with self.assertRaises(ValueError): validate_gemm(meta)
    self.assertEqual(match_gemm(bf16_matrix_uops(51,1536,576))['gemm']['tile_k'],192)
    self.assertNotIn('compute_tiles',match_gemm(bf16_matrix_uops(3,97,576))['gemm'])
    with patch('tinygrad.renderer.xdna_gemm.getenv',return_value=1):
      single = match_gemm(bf16_matrix_uops(2,1536,576))
    self.assertEqual(single['gemm']['tile_k'],192)
    self.assertNotIn('compute_tiles',single['gemm'])
    for m,k,split in ((2,577,0),(2,576,64)):
      self.assertNotIn('tile_k',match_gemm(bf16_matrix_uops(m,64,k,split_k=split))['gemm'])

  def test_rejects_other_dtypes_and_cast_after_product(self):
    self.assertIsNone(match_gemm(bf16_matrix_uops(cast_before=False)))
    for types in ((dtypes.bfloat16,dtypes.float32),(dtypes.float32,dtypes.bfloat16),
                  (dtypes.uint16,dtypes.uint16),(dtypes.float16,dtypes.float16)):
      with self.subTest(types=types): self.assertIsNone(match_gemm(bf16_matrix_uops(input_dtypes=types)))
    self.assertIsNone(match_gemm(bf16_matrix_uops(output_dtype=dtypes.bfloat16)))

  def test_layout_reserves_float32_outputs_for_short_reductions(self):
    for shape in ((5,2000,2),(4,25,2),(5,67,129),(1,1536,576)):
      with self.subTest(shape=shape):
        tm,tn,tk,aoff,boff,size = gemm_layout(shape,2)
        self.assertGreaterEqual(boff,aoff+tm*tk*2)
        self.assertGreaterEqual(size,boff+tk*tn*2)
        self.assertGreaterEqual(size,tm*tn*4)
        self.assertEqual((aoff%64,boff%64,size%64),(0,0,0))
    self.assertEqual(gemm_layout((5,2000,2),2)[-1],512)
    for itemsize in (True,1,3,8):
      with self.assertRaises(ValueError): gemm_layout((5,67,129),itemsize)

  def test_metadata_validates_input_widths_separately(self):
    meta = match_gemm(bf16_matrix_uops())
    # Odd element counts are valid BF16 storage sizes, though not multiples of4.
    self.assertEqual(meta['params'][1]['buffer_size']%4,2)
    self.assertEqual(gemm_input_itemsize(meta['gemm']),2)
    for dtype in (None,True,'float32','uint16','float16'):
      bad = copy.deepcopy(meta)
      bad['gemm']['input_dtype'] = dtype
      with self.subTest(dtype=dtype), self.assertRaises(ValueError): validate_gemm(bad)
    for role in (0,1,2):
      for shrink in (1,2):
        bad = copy.deepcopy(meta)
        bad['params'][role]['buffer_size'] -= shrink
        with self.subTest(role=role,shrink=shrink), self.assertRaises(ValueError): validate_gemm(bad)
    bad = copy.deepcopy(meta)
    del bad['gemm']['input_dtype']
    with self.assertRaises(ValueError): validate_gemm(bad)
    bad = copy.deepcopy(meta)
    bad['size'] = gemm_layout(bad['gemm']['shape'])[-1]
    with self.assertRaises(ValueError): validate_gemm(bad)

  def test_host_scalar_packet_reset_noop_and_continuation(self):
    compiler = os.environ.get('CC') or shutil.which('clang') or shutil.which('cc')
    if compiler is None: self.skipTest('host C++ compiler unavailable')
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      for n,native in ((1,True),(7,True),(31,True),(32,False),(67,False)):
        with self.subTest(n=n,native=native):
          meta = match_gemm(bf16_matrix_uops(5,n,65))
          tm,tn,tk,aoff,boff,size = gemm_layout(meta['gemm']['shape'],2)
          if n == 67: meta['output_size'] = gemm_output_size(meta['gemm']['shape'])
          output_size = meta.get('output_size',size)
          source = json.loads(render_gemm(meta,native_bf16=native))['source']
          source += '''extern "C" unsigned int widen(unsigned short bits) {
  union { float f; unsigned int u; } value = {tg_bf16(bits)};
  return value.u;
}
'''
          path,library = root/f'kernel{n}.cpp',root/f'kernel{n}.so'
          path.write_text(source)
          subprocess.run([compiler,'-O2','-shared','-fPIC','-nostdlib','-ffreestanding','-fno-builtin','-ffp-contract=off',
                          str(path),'-o',str(library)],check=True,capture_output=True)
          dll = ctypes.CDLL(str(library))
          dll.widen.argtypes,dll.widen.restype = [ctypes.c_uint16],ctypes.c_uint32
          for bits in (0,0x8000,1,0x007f,0x0080,0x3f80,0x7f7f,0x7f80,0xff80,0x7f81,0xffc1):
            self.assertEqual(dll.widen(bits),bits<<16)
          kernel = dll.tinygrad_kernel
          kernel.argtypes,kernel.restype = [ctypes.c_void_p,ctypes.c_void_p],None
          inp,out = bytearray([0xa5])*(size+128),bytearray([0xa5])*(output_size+128)
          src = ctypes.addressof((ctypes.c_ubyte*len(inp)).from_buffer(inp))+64
          dst = ctypes.addressof((ctypes.c_ubyte*len(out)).from_buffer(out))+64
          acc = np.zeros((tm,tn),dtype=np.float32)
          rows,cols = tm-1,max(1,tn-1)
          for index,header in enumerate(((rows,cols,tk,1),(0,0,0,0),(rows,cols,1,0),(rows,cols,1,1))):
            inp[64:64+size] = bytes(size)
            struct.pack_into('<4I',inp,64,*header)
            a = (np.arange(tm*tk,dtype=np.float32).reshape(tm,tk)+index)%5-2
            b = (np.arange(tk*tn,dtype=np.float32).reshape(tk,tn)+index)%7-3
            abits,bbits = [(value.view(np.uint32)>>16).astype(np.uint16).tobytes() for value in (a,b)]
            inp[64+aoff:64+aoff+len(abits)] = abits
            inp[64+boff:64+boff+len(bbits)] = bbits
            if header[3]: acc.fill(0)
            if header[0]: acc[:rows,:cols] += a[:rows,:header[2]]@b[:header[2],:cols]
            original = bytes(inp)
            out[64:64+output_size] = bytes([0xa5])*output_size
            kernel(src,dst)
            expected = np.zeros(output_size//4,dtype=np.float32)
            if header[0]: expected[:tm*tn].reshape(tm,tn)[:rows,:cols] = acc[:rows,:cols]
            np.testing.assert_array_equal(np.frombuffer(out,dtype=np.float32,count=output_size//4,offset=64),expected)
            self.assertEqual(bytes(inp),original)
            self.assertEqual(out[:64],bytearray([0xa5])*64)
            self.assertEqual(out[64+output_size:],bytearray([0xa5])*64)

if __name__ == '__main__': unittest.main()
