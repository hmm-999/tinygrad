import ctypes, json, pathlib, shutil, subprocess, tempfile, unittest
import numpy as np
from tinygrad import Context, Tensor, dtypes
from tinygrad.renderer.xdna_q8 import q8_gemv, q8_metadata, validate_q8
from extra.xdna.q4k_weights import decode_q8_row

def inputs(n):
  rng = np.random.default_rng(4501)
  tiles = rng.integers(0,256,(n//32,8,8704),np.uint8)
  scales = rng.integers(0x3b80,0x4000,(n//32,8,256),np.uint16) | (rng.integers(0,2,(n//32,8,256),np.uint16)<<15)
  tiles[:,:,:512] = scales.astype('<u2').view(np.uint8)
  dense = np.stack([decode_q8_row(tiles[i//32],i%32) for i in range(n)])
  return tiles,dense,rng.standard_normal(2048,dtype=np.float32)

class TestXDNAQ8(unittest.TestCase):
  @Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0,XDNA_Q8_CORES=1)
  def test_geometry_and_descriptor(self):
    x = Tensor.empty(2048,device='XDNA')
    for n in (32,512,2048):
      w = Tensor.empty(n//32,8,8704,device='XDNA',dtype=dtypes.uint8)
      call, = q8_gemv(x,w).schedule_linear().src
      self.assertEqual((call.body.arg.outs,call.body.arg.ins),((0,),(1,2)))
      spec = json.loads(call.body.src[2].arg)
      self.assertIn('q8_accumulate',spec.pop('source'))
      design = spec.pop('design')
      self.assertEqual(design.count('aie.core('),1)
      self.assertIn('memref<2176xi32>',design)
      self.assertIn(f'%w[0,0,0,0][1,1,1,{w.numel()//4}]',design)
      validate_q8(spec)
    for dims in ((0,2048),(33,2048),(2080,2048),(32.0,2048),(32,256)):
      with self.subTest(dims=dims), self.assertRaises(ValueError): q8_metadata(*dims)
    good = q8_metadata(32,2048)
    for kw in ({'write':True},{'buffer_size':69632.0},{'scalar':0}):
      with self.subTest(kw=kw), self.assertRaises(ValueError): validate_q8({**good,'params':[*good['params'][:2],{**good['params'][2],**kw}]})
    with self.assertRaises(ValueError): q8_gemv(x,Tensor.empty(1,8,8704,device='XDNA',dtype=dtypes.int8))
    with self.assertRaisesRegex(ValueError,'implementation'): validate_q8({**good,'implementation':'invalid'})
    call, = q8_gemv(x,w,implementation='vector').schedule_linear().src
    vector = json.loads(call.body.src[2].arg)
    self.assertEqual(vector['implementation'],'vector')
    self.assertIn('signed_codes',vector['source'])

  @Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0,XDNA_Q8_CORES=4)
  def test_four_core_dma_interleaves_whole_tiles(self):
    x = Tensor.empty(2048,device='XDNA')
    for n in (128,512,2048):
      w = Tensor.empty(n//32,8,8704,device='XDNA',dtype=dtypes.uint8)
      call, = q8_gemv(x,w).schedule_linear().src
      spec = json.loads(call.body.src[2].arg)
      spec.pop('source')
      design = spec.pop('design')
      validate_q8(spec)
      self.assertEqual(spec['cores'],4)
      self.assertEqual(design.count('aie.core('),4)
      for row in range(n//128):
        self.assertIn(f'%w[0,0,0,{row*4*8*2176}][8,4,4,544][2176,17408,544,1]',design)
      self.assertIn('([] [0, 2176, 4352, 6528])',design)
      self.assertIn('([0, 32, 64, 96] [])',design)
    call, = q8_gemv(x,w,implementation='scalar').schedule_linear().src
    self.assertEqual(json.loads(call.body.src[2].arg)['design'].count('aie.core('),1)
    for n in (32,64,96,160):
      w = Tensor.empty(n//32,8,8704,device='XDNA',dtype=dtypes.uint8)
      call, = q8_gemv(x,w).schedule_linear().src
      self.assertEqual(json.loads(call.body.src[2].arg)['design'].count('aie.core('),1)
    for cores in (2,4,True):
      with self.subTest(cores=cores), self.assertRaisesRegex(ValueError,'cores'): q8_gemv(x,w,cores=cores)

  @unittest.skipUnless(shutil.which('clang++'),'requires host C++ compiler')
  def test_scalar_matches_signed_per_group_products(self):
    tiles,weights,x = inputs(64)
    with tempfile.TemporaryDirectory() as tmp:
      lib = pathlib.Path(tmp)/'q8.so'
      src = pathlib.Path(__file__).resolve().parents[3]/'tinygrad/runtime/support/xdna_q8.cpp'
      subprocess.run(['clang++','-O2','-ffp-contract=off','-fPIC','-shared',str(src),'-o',str(lib)],check=True)
      kernel = ctypes.CDLL(str(lib))
      kernel.q8_reset.argtypes = [ctypes.c_void_p]
      kernel.q8_accumulate.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint]
      out = np.full(64,np.nan,np.float32)
      for row_group,group in enumerate(tiles):
        dest = out[row_group*32:].ctypes.data
        kernel.q8_reset(dest)
        for chunk,tile in enumerate(group): kernel.q8_accumulate(x.ctypes.data,tile.ctypes.data,dest,chunk)
      expected = np.add.accumulate(weights*x,axis=-1,dtype=np.float32)[:,-1]
      np.testing.assert_array_equal(out,expected)
