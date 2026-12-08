import copy, json, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, dtypes
from tinygrad.helpers import ceildiv
from tinygrad.renderer.xdna import affine_tiles
from tinygrad.renderer.xdna_window import affine_batch_window, validate_window
from tinygrad.uop.ops import KernelInfo, Ops, UOp
from test.device.xdna.test_xdna_bf16 import lower, renderer
from test.device.xdna.test_xdna_window import fake_window_program

def stream_kernel(count,offset=0):
  out,a,b,c = [UOp.param(i,dtypes.uint32,(count+(offset if i==1 else 0),)) for i in range(4)]
  r = UOp.range(count,0,dtype=dtypes.int32)
  return UOp.sink(out.index(r).store(a.index(r+offset).load()*b.index(r).load()*c.index(r).load()).end(r),arg=KernelInfo(optimized=True))

class TestXDNAAffineBatch(unittest.TestCase):
  @Context(XDNA_AFFINE_BATCH=1)
  def test_c_arguments_follow_declarations_and_dma_follows_slots(self):
    uops = list(lower(stream_kernel(6144,17)).src[1].src)
    a,b,*_ = [i for i,u in enumerate(uops) if u.op is Ops.PARAM]
    uops[a],uops[b] = uops[b],uops[a]
    spec = json.loads(renderer().render(uops))
    self.assertEqual([p['buffer_size']//4 for p in spec['params']],[6144,6161,6144,6144])
    offsets = [p['offset'] for p in spec['params']]
    args = ', '.join(f'(unsigned int*)(out+{offsets[i]})' for i in (1,0,2,3))
    self.assertIn(f'test({args});',spec['source'])

  @Context(XDNA_AFFINE_BATCH=1,XDNA_POINTWISE=0)
  def test_offset_tail_and_inactive_slots(self):
    for count in (6144,18003):
      with self.subTest(count=count):
        spec = json.loads(lower(stream_kernel(count,17)).src[2].arg)
        spec.pop('source')
        chunk = spec['window']['chunk']
        self.assertEqual((spec['window']['compute_tiles'],spec['batch']%2),(2,0))
        windows = ceildiv(count,chunk)
        # The 6144-lane graph has seven live packets in eight slots.
        if count==6144: self.assertEqual((windows,spec['batch']),(7,8))
        else: self.assertGreater(windows,spec['batch'])
        rng = np.random.default_rng(count)
        buffers = [rng.integers(1,9,p['buffer_size']//4+4,dtype=np.uint32) for p in spec['params']]
        views = [b[2:-2] for b in buffers]
        original = [a.copy() for a in buffers]
        def execute(packet,coords,ends,bases):
          out,a,b,c = [np.frombuffer(packet,np.uint32,ends[0]-coords[0],p['offset']) for p in spec['params']]
          out[:] = a*b*c
        run,submitted = fake_window_program(self,spec,execute)
        run(*(a.ctypes.data for a in views))
        np.testing.assert_array_equal(views[0],views[1][17:]*views[2]*views[3])
        np.testing.assert_array_equal(buffers[0][[0,1,-2,-1]],original[0][[0,1,-2,-1]])
        for buf,expected in zip(buffers[1:],original[1:]): np.testing.assert_array_equal(buf,expected)
        self.assertEqual([len(headers) for headers,_ in submitted],[min(spec['batch'],windows-i) for i in range(0,windows,spec['batch'])])
        with self.assertRaisesRegex(ValueError,'overlapping writable'): run(views[2].ctypes.data,*[a.ctypes.data for a in views[1:]])

  @Context(XDNA_AFFINE_BATCH=1,XDNA_POINTWISE=0)
  def test_selection_and_compute_tile_contract(self):
    sink = stream_kernel(6144)
    uops = list(sink.toposort())
    plan = affine_tiles(uops)
    with patch('tinygrad.renderer.xdna_window.getenv',return_value=1):
      meta = affine_batch_window(uops,plan)[2]
      self.assertEqual(meta['batch'],7)
      self.assertNotIn('compute_tiles',meta['window'])
    with Context(XDNA_AFFINE_BATCH=0): self.assertTrue(json.loads(lower(sink).src[2].arg)['tiled'])
    with patch('tinygrad.renderer.xdna_window.getenv',return_value=0): meta = affine_batch_window(uops,plan)[2]
    for mutations in ({'batch':7},{'window':meta['window']|{'compute_tiles':True}}):
      with self.subTest(mutations=mutations), self.assertRaises(ValueError): validate_window(meta|mutations)
    bad = copy.deepcopy(meta)
    bad['params'][0]['base'] = 0
    with self.assertRaises(ValueError): validate_window(bad)
    for extra in (UOp.range(3,9),UOp(Ops.BARRIER)):
      self.assertIsNone(affine_batch_window([*uops,extra],plan))
    self.assertIsNone(affine_batch_window(uops,(plan[0],6144,6144,plan[3])))
    # Adjacent-window read-modify-write and strided accesses remain on the serial path.
    r,n,chunk,windows = plan
    first = next(iter(windows))
    for offset,stride,span in ((0,4,8),(0,8,4),(-4,4,4)):
      self.assertIsNone(affine_batch_window(uops,(r,n,chunk,windows|{first:(offset,stride,span)})))
