import copy, ctypes, json, os, pathlib, shutil, struct, subprocess, tempfile, unittest
from tinygrad.dtype import dtypes
from tinygrad.renderer.xdna import XDNARenderer
from tinygrad.renderer.xdna_window import validate_window, window_plan
from tinygrad.uop.ops import UOp
from test.device.xdna.test_xdna_window import cache_uops

class TestXDNAWindowBatchRenderer(unittest.TestCase):
  def test_active_word_reserves_another_header_cache_line(self):
    uops = cache_uops()
    # Two selected axes + twelve parameters occupy sixteen words. The new
    # active word must not overlap the first staged parameter at byte 64.
    scalars = [UOp.variable(f'extra{i}',0,1,dtypes.int32).param_like(i+3) for i in range(9)]
    axes,params,meta = window_plan(uops[:3]+scalars+uops[3:])
    self.assertEqual((len(axes),len(params)),(2,12))
    self.assertEqual(meta['params'][0]['offset'],128)
    self.assertEqual(meta['batch'],6)
    validate_window(meta)
    bad = copy.deepcopy(meta)
    bad['params'][0]['offset'] = 64
    with self.assertRaises(ValueError): validate_window(bad)

  def test_batch_metadata_is_bounded_and_required(self):
    meta = window_plan(cache_uops())[2]
    for batch in (1,16): validate_window({**meta,'batch':batch})
    for batch in (0,-1,17,True,False,1.5):
      with self.subTest(batch=batch), self.assertRaises(ValueError): validate_window({**meta,'batch':batch})
    with self.assertRaises(ValueError): validate_window({key:value for key,value in meta.items() if key != 'batch'})

  def test_single_window_does_not_pad_an_empty_batch(self):
    out,inp = UOp.param(0,dtypes.float32,(1,)),UOp.param(1,dtypes.float32,(10000,))
    index = inp.index(9000)
    store = out.index(0).store(index.load())
    chosen,_,meta = window_plan([out,inp,index,store])
    self.assertEqual(chosen,[])
    self.assertEqual(meta['batch'],1)

  def test_zero_axis_wrapper_skips_inactive_packets_and_preserves_bytes(self):
    compiler = os.environ.get('CC') or shutil.which('clang') or shutil.which('cc')
    if compiler is None: self.skipTest('host C compiler unavailable')
    out,inp = [UOp.param(i,dtypes.int32,(1,)) for i in range(2)]
    scalar = UOp.variable('delta',-20,20,dtypes.int32).param_like(2)
    params = [out,inp,scalar]
    meta = {'window':{'axes':[],'chunk':1},'batch':16,'size':256,'params':[
      {'offset':64*(i+1),'size':4,'buffer_size':4,'scalar':i == 2,'write':i == 0,'base':0,'itemsize':4,'step':1,
       'bounds':[-20,20] if i == 2 else None} for i in range(3)]}
    validate_window(meta)
    renderer = XDNARenderer.__new__(XDNARenderer)
    renderer.windowing = [],params,meta
    # Exercise the real wrapper generated around a read-modify-write kernel.
    # With no selected axes, zero loop bounds cannot accidentally hide a call.
    source = json.loads(renderer.render_kernel('body',['out[0] += inp[0]+delta;'],
                       [(name,(param,i == 0)) for i,(name,param) in enumerate(zip(('out','inp','delta'),params))],params))['source']
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      (root/'kernel.c').write_text(source)
      subprocess.run([compiler,'-O2','-shared','-fPIC','-nostdlib','-ffreestanding','-fno-builtin',
                      str(root/'kernel.c'),'-o',str(root/'kernel.so')],check=True,capture_output=True)
      kernel = ctypes.CDLL(str(root/'kernel.so')).tinygrad_kernel
      kernel.argtypes,kernel.restype = [ctypes.c_void_p,ctypes.c_void_p],None
      size,count = meta['size'],len(params)
      incoming,outgoing = bytearray(size*16+128),bytearray([0xa5])*(size*16+128)
      expected = bytearray(size*16)
      for slot in (0,3,15):
        packet = bytearray((i+slot)%256 for i in range(size))
        struct.pack_into('<4I',packet,0,0,0,0,int(slot != 3))
        struct.pack_into('<i',packet,64,10+slot)
        struct.pack_into('<i',packet,128,20-slot)
        struct.pack_into('<i',packet,192,-3)
        incoming[64+slot*size:64+(slot+1)*size] = packet
        if struct.unpack_from('<I',packet,count*4)[0]: struct.pack_into('<i',packet,64,27)
        expected[slot*size:(slot+1)*size] = packet
      original = bytes(incoming)
      src = ctypes.addressof((ctypes.c_ubyte*len(incoming)).from_buffer(incoming))+64
      dst = ctypes.addressof((ctypes.c_ubyte*len(outgoing)).from_buffer(outgoing))+64
      for slot in range(16): kernel(src+slot*size,dst+slot*size)
      self.assertEqual(bytes(incoming),original)
      self.assertEqual(outgoing[64:-64],expected)
      self.assertEqual(outgoing[:64],bytearray([0xa5])*64)
      self.assertEqual(outgoing[-64:],bytearray([0xa5])*64)

if __name__ == '__main__': unittest.main()
