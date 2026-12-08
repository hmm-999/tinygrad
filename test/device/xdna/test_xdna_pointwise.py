import copy, ctypes, json, pathlib, shutil, subprocess, tempfile, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, dtypes
from tinygrad.codegen import to_program
from tinygrad.renderer.xdna_pointwise import match_pointwise, validate_pointwise
from tinygrad.uop.ops import KernelInfo, Ops, UOp
from test.device.xdna.test_xdna_bf16 import lower, renderer

def unary(n=6144, it=dtypes.float32, ot=dtypes.float32, start=0, dest=0, op=lambda x,i:-x, stride=1, slots=(0,1)):
  out,src = UOp.param(slots[0],ot,(n+dest,)),UOp.param(slots[1],it,(stride*n+start,))
  i = UOp.range(n,0,dtype=dtypes.int32)
  x = src.index(i*stride+start).load()
  return UOp.sink(out.index(i+dest).store(op(x,i).cast(ot)).end(i),arg=KernelInfo(optimized=True))

class TestXDNAPointwise(unittest.TestCase):
  def test_program_cache_respects_both_dispatch_selectors(self):
    ast,ren = unary(op=lambda x,i:x+11),renderer()
    programs = []
    for direct,batch,kind in ((1,1,'pointwise'),(0,1,'window'),(0,0,'tiled'),(1,1,'pointwise')):
      with Context(XDNA_POINTWISE=direct,XDNA_AFFINE_BATCH=batch):
        program = to_program(ast,ren)
        spec = json.loads(program.src[2].arg)
        self.assertIn(kind,spec)
        if kind=='window': self.assertGreater(spec['batch'],1)
        if kind=='tiled': self.assertTrue(spec['tiled'])
        programs.append(program)
    self.assertIs(programs[0],programs[-1])

  def test_geometry_and_active_offsets(self):
    for n,start,batch in ((6144,0,2),(18432,6144,6)):
      with self.subTest(n=n), patch('tinygrad.renderer.xdna_pointwise.getenv',return_value=0):
        spec = json.loads(lower(unary(n,start=start,dest=1)).src[2].arg)
        source = spec.pop('source')
        validate_pointwise(spec)
        self.assertEqual(spec['pointwise'],{'trips':n,'chunk':3072,'roles':[1,0],'compute_tiles':2})
        self.assertEqual(n//spec['pointwise']['chunk'],batch)
        self.assertEqual([p['offset'] for p in spec['params']],[4,4*start])
        self.assertNotIn('tg_start',source)
        self.assertNotIn('out[i]=in[i]',source)
    with patch('tinygrad.renderer.xdna_pointwise.getenv',return_value=1):
      _,meta = match_pointwise(list(unary().toposort()))
      self.assertEqual(meta['pointwise']['compute_tiles'],1)
    with Context(XDNA_POINTWISE=0):
      self.assertNotIn('pointwise',json.loads(lower(unary(6144,op=lambda x,i:x+7)).src[2].arg))

  @unittest.skipUnless(shutil.which('clang'),'requires host clang to exercise generated direct kernel')
  def test_mixed_scalar_storage_and_guarded_views(self):
    n,start,dest = 18432,1,3
    program = lower(unary(n,dtypes.int16,dtypes.int32,start,dest,lambda x,i:x.cast(dtypes.int32)*3+7,slots=(1,0)))
    # Exercise both a reversed input/output signature and reversed C parameter declarations.
    uops = list(program.src[1].src)
    a,b = [i for i,u in enumerate(uops) if u.op is Ops.PARAM]
    uops[a],uops[b] = uops[b],uops[a]
    spec = json.loads(renderer().render(uops))
    source = spec.pop('source')
    validate_pointwise(spec)
    self.assertEqual(spec['pointwise']['roles'],[0,1])
    self.assertEqual([p['itemsize'] for p in spec['params']],[2,4])
    with tempfile.TemporaryDirectory() as td:
      so = pathlib.Path(td)/'kernel.so'
      subprocess.run(['clang','-shared','-fPIC','-O2','-x','c','-','-o',str(so)],input=source,text=True,capture_output=True,check=True)
      kernel = ctypes.CDLL(str(so)).tinygrad_kernel
      kernel.argtypes,kernel.restype = [ctypes.c_void_p,ctypes.c_void_p],None
      rng = np.random.default_rng(3105)
      inp = rng.integers(-32768,32768,n+start,dtype=np.int16)
      out = np.full(n+dest+1,-241902,np.int32)
      chunk = spec['pointwise']['chunk']
      for offset in range(0,n,chunk):
        kernel(inp.ctypes.data+2*(start+offset),out.ctypes.data+4*(dest+offset))
      np.testing.assert_array_equal(out[dest:-1],inp[start:].astype(np.int32)*3+7)
      np.testing.assert_array_equal(np.r_[out[:dest],out[-1]],-241902)

  def test_boundaries_and_global_lane_uses(self):
    for options in ({'n':2048},{'n':8191},{'n':262144},{'stride':2},{'slots':(2,3)},
                    {'op':lambda x,i:x+i.cast(dtypes.float32)}, {'op':lambda x,i:(i<2048).where(x,x*2)}):
      with self.subTest(options=options): self.assertIsNone(match_pointwise(list(unary(**options).toposort())))
    ops = list(unary().toposort())
    store = next(u for u in ops if u.op is Ops.STORE)
    i = next(u for u in ops if u.op is Ops.RANGE)
    inp = next(u for u in ops if u.op is Ops.LOAD).src[0].src[0]
    for changed in (store.src[0].store(inp.index(i).load()+inp.index(i+1).load()),inp.index(i).store(store.src[1]),
                    store.src[0].store(inp.index(i).load(UOp.const(0.,dtypes.float32),i<2048))):
      with self.subTest(changed=changed.op):
        self.assertIsNone(match_pointwise(list(changed.end(i).toposort())))

  def test_invalid_metadata(self):
    _,meta = match_pointwise(list(unary().toposort()))
    for field,value in (('roles',[True,0]),('roles',[0,0]),('chunk',5),('chunk',16),('trips',True),('compute_tiles',3)):
      with self.subTest(field=field,value=value), self.assertRaises(ValueError):
        validate_pointwise(meta|{'pointwise':meta['pointwise']|{field:value}})
    for field,value in (('scalar',True),('write',1),('itemsize',3),('offset',-4),('offset',1),('offset',8),('buffer_size',4)):
      with self.subTest(field=field,value=value), self.assertRaises(ValueError):
        bad = copy.deepcopy(meta)
        bad['params'][0][field] = value
        validate_pointwise(bad)
