import copy, ctypes, json, pathlib, shutil, subprocess, tempfile, unittest
import numpy as np
from tinygrad import dtypes
from tinygrad.renderer.xdna_window import validate_window, window_plan
from tinygrad.uop.ops import KernelInfo, UOp
from test.device.xdna.test_xdna_bf16 import lower
from test.device.xdna.test_xdna_window import fake_window_program

def tap_kernel(width=6144, delta=None, stride=1, inplace=False):
  offsets = [t*(width if delta is None else delta) for t in range(4)]
  n = stride*width+offsets[-1]+3
  out,inp,weight = [UOp.param(i,dtypes.float32,(size,)) for i,size in enumerate((n if inplace else width,n,n))]
  r = UOp.range(width,0,dtype=dtypes.int32)
  a = out if inplace else inp
  terms = [a.index(r*stride+j+3).load()*weight.index(r*stride+j+3).load() for j in offsets]
  store = out.index(r).store(terms[0]+terms[1]+terms[2]+terms[3])
  return UOp.sink(store.end(r),arg=KernelInfo(optimized=True))

class TestXDNAWindowPlanes(unittest.TestCase):
  @unittest.skipUnless(shutil.which('clang'),'requires host clang to exercise generated packet code')
  def test_four_tap_read_only_planes_and_partial_last_packet(self):
    width = 6144
    program = lower(tap_kernel(width))
    meta = json.loads(program.src[2].arg)
    source = meta.pop('source')
    validate_window(meta)
    expected_planes = [3+i*width for i in range(4)]
    self.assertEqual([p.get('planes') for p in meta['params']],[None,expected_planes,expected_planes])
    self.assertGreater(meta['window']['chunk'],width//16)
    self.assertNotEqual(width%meta['window']['chunk'],0)
    rng = np.random.default_rng(10)
    a,b = [rng.integers(-10,10,3+4*width,dtype=np.int32).astype(np.float32) for _ in range(2)]
    output = np.zeros(width+2,dtype=np.float32)
    with tempfile.TemporaryDirectory() as directory:
      library = pathlib.Path(directory)/'kernel.so'
      subprocess.run(['clang','-O2','-ffreestanding','-fno-builtin','-shared','-fPIC','-x','c','-','-o',str(library)],
                     input=source,text=True,check=True,capture_output=True)
      kernel = ctypes.CDLL(str(library)).tinygrad_kernel
      kernel.argtypes = [ctypes.c_void_p,ctypes.c_void_p]
      def execute(packet,coords,ends,bases):
        cbuf = ctypes.c_ubyte*len(packet)
        new = cbuf()
        kernel(cbuf.from_buffer(packet),new)
        packet[:] = bytes(new)
      runtime,calls = fake_window_program(self,meta,execute,[dtypes.float32]*3)
      for _ in range(2):
        runtime(output[1:-1].ctypes.data,a.ctypes.data,b.ctypes.data)
        np.testing.assert_array_equal(output[1:-1],(a[3:]*b[3:]).reshape(4,width).sum(axis=0))
        b[3+2*width:3+3*width] += 2
      self.assertEqual(len(calls),2)
      np.testing.assert_array_equal(output[[0,-1]],0.)

  def test_planner_excludes_overlapping_strided_and_writable_planes(self):
    for options in ({'delta':6143},{'stride':2}):
      with self.subTest(options=options):
        _,_,meta = window_plan(list(tap_kernel(**options).toposort()))
        self.assertTrue(all('planes' not in p for p in meta['params']))
    with self.assertRaisesRegex(NotImplementedError,'bounded independent'):
      window_plan(list(tap_kernel(inplace=True).toposort()))

  def test_malformed_plane_metadata(self):
    _,_,meta = window_plan(list(tap_kernel().toposort()))
    idx = next(i for i,p in enumerate(meta['params']) if 'planes' in p)
    for overrides in ({'write':True},{'step':2},{'base':0},{'planes':[]},{'planes':[1,True]},
                      {'planes':[3,4]},{'planes':[3,24576]},{'size':64}):
      with self.subTest(overrides=overrides), self.assertRaises(ValueError):
        bad = copy.deepcopy(meta)
        bad['params'][idx].update(overrides)
        validate_window(bad)
