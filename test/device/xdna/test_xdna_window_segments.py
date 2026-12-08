import copy, json, unittest
from unittest.mock import patch
from tinygrad import dtypes
from tinygrad.renderer.xdna_window import validate_window, window_plan
from tinygrad.uop.ops import UOp, KernelInfo
from test.device.xdna.test_xdna_bf16 import renderer

def row_kernel(extra_read=False, mixed_stride=False, unknown_guard=False, width=387):
  out,src = [UOp.param(i,dtypes.float32,(n,)) for i,n in enumerate((16*width,6144))]
  row,lane = [UOp.range(n,i,dtype=dtypes.int32) for i,n in enumerate((16,width))]
  zero = UOp.const(0.,dtypes.float32)
  runs = [(0,4,119),(1920,160,248),(3840,259,376)]
  values = []
  for bias,lo,hi in runs:
    addr = src.index(row*row.const_like(129 if mixed_stride and bias else 128)+lane+lane.const_like(bias))
    gate = (lane.const_like(lo-1)<lane)&(lane<lane.const_like(hi))
    if unknown_guard and bias==3840: gate = (lane%lane.const_like(2)).eq(lane.const_like(0))
    values.append(addr.load(zero,gate))
    if extra_read and bias==0: values.append(addr.load())
  store = out.index(row*row.const_like(width)+lane).store(sum(values[1:],values[0]))
  # Keep the authored outer/inner loop order, like the code generator's linear list.
  prefix = list(dict.fromkeys(u for root in (out,src,row,lane) for u in root.toposort()))
  return [*prefix,*[u for u in store.toposort() if u not in prefix],store.end(lane),store.end(row),
          UOp.sink(store.end(row),arg=KernelInfo(name='row_pack',optimized=True))]

class TestXDNAWindowSegments(unittest.TestCase):
  def test_masked_row_segments_and_kernel_offsets(self):
    uops = row_kernel()
    with patch('tinygrad.renderer.xdna_window.getenv',return_value=0): meta = json.loads(renderer().render(uops))
    source = meta.pop('source')
    validate_window(meta)
    self.assertEqual(meta['window'],{'axes':[16,387],'chunk':387,'compute_tiles':2})
    p = meta['params'][1]
    self.assertEqual(p['segments'],[[0,4,119],[1920,160,248],[3840,259,376]])
    self.assertEqual(p['size'],4*(115+88+117))
    self.assertEqual(meta['batch'],16)
    # The emitted pointer for each INDEX maps the first active lane onto the
    # next packed run, including nonzero low bounds and holes between lane ranges.
    for offset in (-4,-45,-56): self.assertIn(f'data1_6144+(Lidx1+({offset}))',source)
    with patch('tinygrad.renderer.xdna_window.getenv',return_value=1):
      self.assertNotIn('compute_tiles',window_plan(uops)[2]['window'])

  def test_all_loads_of_each_index_contribute_to_proof(self):
    _,_,meta = window_plan(row_kernel(extra_read=True))
    self.assertEqual(meta['params'][1]['segments'][0],[0,0,387])
    # A mismatch in outer-row stride or an unrecognized last mask whose full
    # lane extent crosses the allocation requires the ordinary window plan.
    for options in ({'mixed_stride':True},{'unknown_guard':True},{'width':4096}):
      with self.subTest(options=options):
        _,_,meta = window_plan(row_kernel(**options))
        self.assertNotIn('segments',meta['params'][1])

  def test_metadata_rejects_invalid_segments(self):
    _,_,meta = window_plan(row_kernel())
    for changes in ({'write':True},{'scalar':True},{'step':2},{'planes':[0,2000]},{'base':['axis',1]},
                    {'base':-5},{'base':2200},{'size':4},{'segments':[]},{'segments':[[0,4,119],[119,0,128]]},
                    {'segments':[[0,4,119],[1920,0,388]]},{'segments':[[0,4,119],[1920,True,119]]}):
      with self.subTest(changes=changes), self.assertRaises(ValueError):
        invalid = copy.deepcopy(meta)
        invalid['params'][1].update(changes)
        validate_window(invalid)
    for tiles,batch in ((True,16),(1,16),(4,16),(2,8)):
      with self.subTest(tiles=tiles,batch=batch), self.assertRaises(ValueError):
        validate_window(meta|{'batch':batch,'window':meta['window']|{'compute_tiles':tiles}})
    with self.assertRaises(ValueError): validate_window(meta|{'window':meta['window']|{'chunk':386}})
    dense = window_plan(row_kernel(unknown_guard=True))[2]
    with self.assertRaises(ValueError): validate_window(dense|{'window':dense['window']|{'compute_tiles':2}})
