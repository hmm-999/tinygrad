import copy, ctypes, unittest
from types import SimpleNamespace
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.renderer.xdna_window import difference_bounds, normalize_index, window_plan, validate_window, window_steps
from tinygrad.runtime.ops_xdna import XDNAProgram, strided_storage_view, unpack_kernel
from tinygrad.uop.ops import Ops, UOp
from test.device.xdna.test_xdna_gemm import matrix_uops
from test.device.xdna import test_xdna

def cache_uops(capacity=1024,tokens=4):
  out,inp = UOp.param(0,dtypes.float32,(2*3*capacity*64,)),UOp.param(1,dtypes.float32,(2*3*tokens*64,))
  pos = UOp.variable('position',0,capacity-tokens,dtypes.int32).param_like(2)
  kv,head,token,channel = ranges = [UOp.range(n,i,dtype=dtypes.int32) for i,n in enumerate((2,3,tokens,64))]
  dest = out.index((kv*3+head)*capacity*64+(pos+token)*64+channel)
  src = inp.index(((kv*3+head)*tokens+token)*64+channel)
  store = dest.store(value:=src.load())
  return [out,inp,pos,*ranges,dest,src,value,store,*[store.end(r) for r in reversed(ranges)]]

class TestXDNAWindow(unittest.TestCase):
  def test_symbolic_cache_windows(self):
    chosen,_,meta = window_plan(cache_uops())
    self.assertEqual(len(chosen),2)
    self.assertEqual(unpack_kernel(test_xdna.TestXDNACompilerContract.executable(meta))[0],meta)
    self.assertLessEqual(meta['size'],16384)
    for pos in (0,17,1020):
      steps = list(window_steps(meta,(100,200,pos)))
      self.assertEqual(len(steps),6)
      for coords,ends,bases in steps:
        kv,head = coords
        self.assertEqual(ends,[kv+1,head+1])
        self.assertEqual(bases,[(kv*3+head)*1024*64+pos*64,(kv*3+head)*4*64,0])
        self.assertEqual([p['size'] for p in meta['params']],[4*64*4,4*64*4,4])
    for pos in (-1,1021):
      with self.assertRaisesRegex(ValueError,'scalar'): list(window_steps(meta,(100,200,pos)))

  def test_shared_heads_and_tail(self):
    h,t,d = ranges = [UOp.range(n,i,dtype=dtypes.int32) for i,n in enumerate((9,257,64))]
    out,inp = UOp.param(0,dtypes.float32,(9*257*64,)),UOp.param(1,dtypes.float32,(3*1024*64,))
    oi,ii = out.index((h*257+t)*64+d),inp.index((h//3)*1024*64+t*64+d)
    store = oi.store(v:=ii.load())
    _,_,meta = window_plan([out,inp,*ranges,oi,ii,v,store,*[store.end(r) for r in reversed(ranges)]])
    seen = []
    for (head,start),(_,end),bases in window_steps(meta,(100,200)):
      self.assertEqual(bases,[(head*257+start)*64,(head//3)*1024*64+start*64])
      self.assertTrue((end-start)*64*4 <= min(p['size'] for p in meta['params']))
      seen.extend((head,tok) for tok in range(start,end))
    self.assertEqual(seen,[(h,t) for h in range(9) for t in range(257)])

  def test_does_not_split_reduction_state(self):
    with self.assertRaises(NotImplementedError): window_plan(matrix_uops(2,3,10000))

  def test_strided_cache_reduction(self):
    out,scores,cache = [UOp.param(i,dtypes.float32,(n,)) for i,n in enumerate((576,9216,393216))]
    pos = UOp.variable('position',0,1023,dtypes.int32).param_like(3)
    h = UOp.range(9,0,dtype=dtypes.int32)
    d = UOp.range(64,1,dtype=dtypes.int32)
    d = d.replace(src=(d.src[0].after(h),))
    t = UOp.range(pos+1,2,dtype=dtypes.int32)
    t = t.replace(src=(t.src[0].after(d),))
    acc = UOp.param(4,dtypes.float32,(1,),addrspace=AddrSpace.REG).replace(op=Ops.BUFFER)
    ai,si,ci,oi = acc.index(0),scores.index(h*1024+t),cache.index(196608+(h//3)*65536+t*64+d),out.index(h*64+d)
    init = ai.store(0.)
    read = ai.load()
    update = ai.store(read+si.load()*ci.load())
    end = update.end(t)
    store = oi.store(acc.after(end).index(0).load())
    _,_,meta = window_plan([out,scores,cache,pos,acc,h,d,ai,init,t,si,ci,read,update,end,oi,store,store.end(d),store.end(h)])
    self.assertEqual(meta['window'],{'axes':[9,64],'chunk':1})
    self.assertEqual([p['step'] for p in meta['params']],[1,1,64,1])
    self.assertEqual([p['size'] for p in meta['params']],[4,4096,4096,4])
    steps = list(window_steps(meta,(100,200,300,1023)))
    self.assertEqual(len(steps),576)
    for (head,channel),_,bases in steps:
      self.assertEqual(bases,[head*64+channel,head*1024,196608+(head//3)*65536+channel,0])

  def test_strided_runtime_preserves_gaps_and_clips_padding(self):
    class Packet:
      def write(self,data): self.data = bytes(data)
      def read(self,n): return self.data[:n]
    inp,out = Packet(),Packet()
    source = (ctypes.c_uint32*11)(*[0x7fc00000+i for i in range(11)])
    dest = (ctypes.c_uint32*11)(*[0xa5a5a5a5]*11)
    meta = {'window':{'axes':[],'chunk':1},'size':192,'params':[
      {'offset':offset,'size':16,'buffer_size':36,'scalar':False,'write':write,'base':base,'itemsize':4,'step':3,'bounds':None}
      for offset,write,base in ((64,True,-2),(128,False,1))]}
    validate_window(meta)
    def run(buffers,timeout_ms):
      data = bytearray(inp.data)
      data[64:80] = data[128:144]
      out.write(data)
    program = SimpleNamespace(meta=meta,signature=[(None,AddrSpace.GLOBAL,dtypes.uint32,(9,))]*2,
                            dev=SimpleNamespace(packet_in=inp,packet_out=out,raw=SimpleNamespace(run=run)))
    XDNAProgram._window(program,(ctypes.addressof(dest)+4,ctypes.addressof(source)+4),False,None)
    expected = [0xa5a5a5a5]*11
    # Output lanes address -2,1,4,7; input lanes address 1,4,7,10.
    # The invalid input tail is zero-filled and the invalid output prefix is skipped.
    expected[2],expected[5],expected[8] = source[5],source[8],0
    self.assertEqual(list(dest),expected)

  def test_window_storage_widths_and_clipped_strides(self):
    class Packet:
      def write(self,data): self.data = bytes(data)
      def read(self,n): return self.data[:n]
    for dtype in (dtypes.uint8,dtypes.float16,dtypes.float32,dtypes.uint64):
      width = dtype.itemsize
      for step in (1,3,64):
        n = 2*step+3
        for output_base,input_base in ((1-step,1),(0,0),(n-1,n-1),(n,n),(-2*step,-2*step),(n+step,0),(0,n+step)):
          with self.subTest(dtype=dtype,step=step,bases=(output_base,input_base)):
            # The unaligned three-byte prefix and suffix guard both buffers.
            payload = bytes((i*29+128)%256 for i in range(n*width))
            initial = bytes([0xa5])*(3+n*width+13)
            source = (ctypes.c_ubyte*len(initial)).from_buffer_copy(initial[:3]+payload+initial[-13:])
            dest = (ctypes.c_ubyte*len(initial)).from_buffer_copy(initial)
            inp,out = Packet(),Packet()
            meta = {'window':{'axes':[],'chunk':1},'size':192,'params':[
              {'offset':offset,'size':4*width,'buffer_size':n*width,'scalar':False,'write':write,
               'base':base,'itemsize':width,'step':step,'bounds':None}
              for offset,write,base in ((64,True,output_base),(128,False,input_base))]}
            validate_window(meta)
            def run(buffers,timeout_ms):
              packet = bytearray(inp.data)
              packet[64:64+4*width] = packet[128:128+4*width]
              out.write(packet)
            program = SimpleNamespace(meta=meta,signature=[(None,AddrSpace.GLOBAL,dtype,(n,))]*2,
                                      dev=SimpleNamespace(packet_in=inp,packet_out=out,raw=SimpleNamespace(run=run)))
            XDNAProgram._window(program,(ctypes.addressof(dest)+3,ctypes.addressof(source)+3),False,None)
            expected = bytearray(initial)
            for lane in range(4):
              di,si = output_base+lane*step,input_base+lane*step
              if 0 <= di < n:
                expected[3+di*width:3+(di+1)*width] = payload[si*width:(si+1)*width] if 0 <= si < n else bytes(width)
            self.assertEqual(bytes(dest),expected)
            self.assertEqual(bytes(source),initial[:3]+payload+initial[-13:])

  def test_storage_view_stops_at_last_selected_element(self):
    for itemsize in (1,2,4,8):
      for count,step in ((1,65536),(7,64),(9,1)):
        span = ((count-1)*step+1)*itemsize
        data = (ctypes.c_ubyte*span)()
        view = strided_storage_view(ctypes.addressof(data),count,itemsize,step)
        self.assertEqual(len(view.obj),span)
        self.assertEqual((len(view),view.nbytes),(count,count*itemsize))
    for count,itemsize,step in ((0,4,1),(1,3,1),(1,4,0)):
      with self.assertRaises(ValueError): strided_storage_view(0,count,itemsize,step)

  def test_reduction_of_small_slice(self):
    out,inp = UOp.param(0,dtypes.float32,(1,)),UOp.param(1,dtypes.float32,(17*576,))
    acc = UOp.param(2,dtypes.float32,(1,),addrspace=AddrSpace.REG).replace(op=Ops.BUFFER)
    r = UOp.range(576,0,dtype=dtypes.int32)
    init = acc.index(0).store(0.)
    ai,ii,oi = acc.index(0),inp.index(16*576+r),out.index(0)
    update = ai.store(ai.load()+ii.load())
    end = update.end(r)
    output = oi.store(acc.after(end).index(0).load())
    _,_,meta = window_plan([out,inp,acc,init,r,ai,ii,update,end,oi,output])
    self.assertEqual(meta['window'],{'axes':[],'chunk':1})
    self.assertEqual(list(window_steps(meta,(100,200))),[([],[],[0,9216])])
    self.assertEqual(meta['params'][1]['size'],576*4)

  def test_shifted_offset_cancellation(self):
    pos = UOp.variable('position',0,1023,dtypes.int32)
    lane = UOp.variable('lane',0,31,dtypes.int32)
    self.assertEqual(difference_bounds((pos<<6)+lane,(pos<<6)+32),(-32,-1))

  def test_symbolic_reshape_index(self):
    length = UOp.variable('length',1,128,dtypes.int32)
    h,t,d = UOp.range(9,0,dtype=dtypes.int32),UOp.range(length,1,dtype=dtypes.int32),UOp.range(64,2,dtype=dtypes.int32)
    flat = (length<<6)*h+t
    a,b = flat%length,flat//length+d
    index = (a<<6)+(b&63)+(((((a//length+(b>>6)%9)//3)+a//length)%3)<<13)
    normalized = normalize_index(index)
    expected = (h//3)*8192+t*64+d
    self.assertEqual(difference_bounds(normalized,expected),(0,0))
    # A different RANGE bound does not justify cancelling a remainder.
    wider = UOp.range(256,3,dtype=dtypes.int32)
    self.assertIsNot(normalize_index((length*h+wider)%length),wider)

  def test_address_overflow_is_rejected(self):
    r = UOp.range(4,0,dtype=dtypes.int32)
    for index in (r*(2**30),r<<30,r+(2**31-2)):
      with self.assertRaisesRegex(NotImplementedError,'overflow'): normalize_index(index)

  def test_rejects_invalid_metadata(self):
    meta = window_plan(cache_uops())[2]
    for expr in (['arg',0],['axis',2],['div',1,0],['shl',1,31],['add',2**31-1,1],['unknown',0,1]):
      bad = copy.deepcopy(meta)
      bad['params'][0]['base'] = expr
      with self.assertRaises(ValueError): validate_window(bad)
    bad = copy.deepcopy(meta)
    bad['window']['axes'][0] = ['axis',0]
    with self.assertRaises(ValueError): validate_window(bad)
    for key,value in (('offset',0),('size',0),('itemsize',3),('buffer_size',True),('step',0),('step',2**30)):
      bad = copy.deepcopy(meta)
      bad['params'][0][key] = value
      with self.assertRaises(ValueError): validate_window(bad)

if __name__ == '__main__': unittest.main()
