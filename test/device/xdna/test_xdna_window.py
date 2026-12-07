import copy, ctypes, struct, threading, unittest
from types import SimpleNamespace
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.renderer.xdna_window import difference_bounds, normalize_index, window_plan, validate_window, window_steps
from tinygrad.runtime.ops_xdna import XDNAProgram, strided_storage_view, unpack_kernel
from tinygrad.uop.ops import Ops, UOp
from test.device.xdna.test_xdna_gemm import matrix_uops
from test.device.xdna import test_xdna

def window_param(offset,size,buffer_size,base,write=False,itemsize=4,step=1):
  return {'offset':offset,'size':size,'buffer_size':buffer_size,'scalar':False,'write':write,
          'base':base,'itemsize':itemsize,'step':step,'bounds':None}

def fake_window_program(test,meta,execute,dtypes_=None):
  """Exercise the real host runtime, emulating one kernel invocation per DMA slot."""
  validate_window(meta)
  class Packet:
    def __init__(self,capacity): self.capacity,self.data = capacity,b''
    def write(self,data):
      test.assertLessEqual(len(data),self.capacity)
      self.data = bytes(data)
    def read(self,size):
      test.assertLessEqual(size,len(self.data))
      return self.data[:size]
  calls = []
  raw = SimpleNamespace(lock=threading.RLock(),check_open=lambda:None,load=lambda *args:None,fail_at=None)
  dev = SimpleNamespace(raw=raw,packet_in=Packet(16384),packet_out=Packet(16384),batch_in=Packet(16*16384),batch_out=Packet(16*16384))
  def run(buffers,timeout_ms):
    pair = (dev.packet_in,dev.packet_out) if meta['batch'] == 1 else (dev.batch_in,dev.batch_out)
    test.assertEqual(tuple(buffers),pair)
    inp,out = pair
    test.assertEqual(len(inp.data),meta['size']*meta['batch'])
    test.assertEqual(out.data,b'\xa5'*len(inp.data))
    result,headers = bytearray(),[]
    axes,params = len(meta['window']['axes']),len(meta['params'])
    for slot in range(meta['batch']):
      packet = bytearray(inp.data[slot*meta['size']:(slot+1)*meta['size']])
      header = struct.unpack_from('<'+'i'*(2*axes+params+1),packet)
      test.assertIn(header[-1],(0,1))
      if header[-1]:
        headers.append(header)
        execute(packet,header[:axes],header[axes:2*axes],header[2*axes:-1])
      else: test.assertEqual(packet,bytes(meta['size']))
      result.extend(packet)
    calls.append((headers,timeout_ms))
    out.write(result)
    if len(calls) == raw.fail_at: raise RuntimeError('injected window dispatch failure')
  raw.run = run
  program = XDNAProgram.__new__(XDNAProgram)
  program.meta,program.dev,program.pdi,program.instructions = meta,dev,b'pdi',b'inst'
  if dtypes_ is None: dtypes_ = [dtypes.int32 if p['scalar'] else dtypes.uint32 for p in meta['params']]
  program.signature = [(None,AddrSpace.ALU if p['scalar'] else AddrSpace.GLOBAL,dtype,(p['buffer_size']//dtype.itemsize,))
                       for p,dtype in zip(meta['params'],dtypes_)]
  return program,calls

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
    meta = {'window':{'axes':[],'chunk':1},'size':192,'batch':1,'params':[
      {'offset':offset,'size':16,'buffer_size':36,'scalar':False,'write':write,'base':base,'itemsize':4,'step':3,'bounds':None}
      for offset,write,base in ((64,True,-2),(128,False,1))]}
    validate_window(meta)
    def run(buffers,timeout_ms):
      data = bytearray(inp.data)
      self.assertEqual(struct.unpack_from('<I',data,8)[0],1)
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
            meta = {'window':{'axes':[],'chunk':1},'size':192,'batch':1,'params':[
              {'offset':offset,'size':4*width,'buffer_size':n*width,'scalar':False,'write':write,
               'base':base,'itemsize':width,'step':step,'bounds':None}
              for offset,write,base in ((64,True,output_base),(128,False,input_base))]}
            validate_window(meta)
            def run(buffers,timeout_ms):
              packet = bytearray(inp.data)
              self.assertEqual(struct.unpack_from('<I',packet,8)[0],1)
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

  def test_batched_windows_preserve_bits_canaries_and_zero_tails(self):
    for count in (1,15,16,17,33):
      for dtype in (dtypes.uint8,dtypes.float16,dtypes.float32,dtypes.uint64):
        with self.subTest(count=count,dtype=dtype):
          width = dtype.itemsize
          payload = bytes((i*29+128)%256 for i in range(count*width))
          initial = b'\xa5'*(3+len(payload)+13)
          source = (ctypes.c_ubyte*len(initial)).from_buffer_copy(initial[:3]+payload+initial[-13:])
          dest = (ctypes.c_ubyte*len(initial)).from_buffer_copy(initial)
          meta = {'window':{'axes':[count],'chunk':1},'size':192,'batch':16,'params':[
            window_param(offset,width,count*width,['axis',0],write=write,itemsize=width) for offset,write in ((64,True),(128,False))]}
          def execute(packet,coords,ends,bases):
            self.assertEqual((ends,bases),((coords[0]+1,),(coords[0],coords[0])))
            packet[64:64+width] = packet[128:128+width]
          program,calls = fake_window_program(self,meta,execute,[dtype,dtype])
          elapsed = program(ctypes.addressof(dest)+3,ctypes.addressof(source)+3,wait=True,timeout=123)
          self.assertGreaterEqual(elapsed,0)
          self.assertEqual(bytes(dest),initial[:3]+payload+initial[-13:])
          self.assertEqual(bytes(source),initial[:3]+payload+initial[-13:])
          self.assertEqual([len(headers) for headers,_ in calls],[min(16,count-start) for start in range(0,count,16)])
          self.assertTrue(all(timeout == 123 for _,timeout in calls))

  def test_overlapping_recurrence_flushes_before_reading_next_window(self):
    count = 19
    storage = (ctypes.c_uint32*(count+3))(*([0xa5a5a5a5]*(count+3)))
    storage[1] = 7
    meta = {'window':{'axes':[count],'chunk':1},'size':128,'batch':16,'params':[
      window_param(64,8,(count+1)*4,['axis',0],write=True)]}
    def execute(packet,coords,ends,bases): struct.pack_into('<I',packet,68,struct.unpack_from('<I',packet,64)[0]+1)
    program,calls = fake_window_program(self,meta,execute)
    program(ctypes.addressof(storage)+4)
    self.assertEqual(list(storage),[0xa5a5a5a5,*range(7,7+count+1),0xa5a5a5a5])
    self.assertEqual([len(headers) for headers,_ in calls],[1]*count)

  def test_nonadjacent_pending_overlap_flushes_before_staging(self):
    storage = (ctypes.c_uint32*5)(0xa5a5a5a5,10,20,30,0xa5a5a5a5)
    meta = {'window':{'axes':[5],'chunk':1},'size':128,'batch':16,'params':[
      window_param(64,4,12,['mod',['axis',0],3],write=True)]}
    def execute(packet,coords,ends,bases): struct.pack_into('<I',packet,64,struct.unpack_from('<I',packet,64)[0]+1)
    program,calls = fake_window_program(self,meta,execute)
    program(ctypes.addressof(storage)+4)
    self.assertEqual(list(storage),[0xa5a5a5a5,12,22,31,0xa5a5a5a5])
    self.assertEqual([len(headers) for headers,_ in calls],[3,2])

  def test_overlapping_masked_stores_preserve_previous_packet_results(self):
    storage = (ctypes.c_uint32*4)(0xa5a5a5a5,100,200,0xa5a5a5a5)
    meta = {'window':{'axes':[3],'chunk':1},'size':128,'batch':16,'params':[window_param(64,8,8,0,write=True)]}
    def execute(packet,coords,ends,bases): struct.pack_into('<I',packet,64+4*(coords[0]%2),10+coords[0])
    program,calls = fake_window_program(self,meta,execute)
    program(ctypes.addressof(storage)+4)
    self.assertEqual(list(storage),[0xa5a5a5a5,12,11,0xa5a5a5a5])
    self.assertEqual([len(headers) for headers,_ in calls],[1,1,1])

  def test_batched_symbolic_position_is_read_on_every_invocation(self):
    count,capacity = 19,64
    source = (ctypes.c_uint32*count)(*[0x7fc00001+i for i in range(count)])
    storage = (ctypes.c_uint32*(capacity+2))()
    meta = {'window':{'axes':[count],'chunk':1},'size':256,'batch':16,'params':[
      window_param(64,4,capacity*4,['add',['axis',0],['arg',2]],write=True),
      window_param(128,4,count*4,['axis',0]),
      {'offset':192,'size':4,'buffer_size':4,'scalar':True,'write':False,'base':0,'itemsize':4,'step':1,'bounds':[0,capacity-count]}]}
    def execute(packet,coords,ends,bases):
      self.assertEqual(bases[0],coords[0]+struct.unpack_from('<i',packet,192)[0])
      packet[64:68] = packet[128:132]
    program,calls = fake_window_program(self,meta,execute)
    for pos in (0,17,capacity-count):
      for i in range(capacity+2): storage[i] = 0xa5a5a5a5
      program(ctypes.addressof(storage)+4,ctypes.addressof(source),pos)
      expected = [0xa5a5a5a5]*(capacity+2)
      expected[pos+1:pos+1+count] = source
      self.assertEqual(list(storage),expected)
    self.assertEqual([len(headers) for headers,_ in calls],[16,3]*3)

  def test_failed_dispatch_does_not_scatter_its_outputs(self):
    count = 19
    source = (ctypes.c_uint32*count)(*range(count))
    storage = (ctypes.c_uint32*(count+2))(*([0xa5a5a5a5]*(count+2)))
    meta = {'window':{'axes':[count],'chunk':1},'size':192,'batch':16,'params':[
      window_param(offset,4,count*4,['axis',0],write=write) for offset,write in ((64,True),(128,False))]}
    def execute(packet,coords,ends,bases): packet[64:68] = packet[128:132]
    program,calls = fake_window_program(self,meta,execute)
    program.dev.raw.fail_at = 2
    with self.assertRaisesRegex(RuntimeError,'dispatch failure'): program(ctypes.addressof(storage)+4,ctypes.addressof(source))
    self.assertEqual(list(storage),[0xa5a5a5a5,*range(16),*([0xa5a5a5a5]*4)])
    self.assertEqual([len(headers) for headers,_ in calls],[16,3])

  def test_exact_and_sliced_writable_parameter_aliases_are_rejected(self):
    storage = (ctypes.c_uint32*20)(*range(20))
    meta = {'window':{'axes':[16],'chunk':1},'size':192,'batch':16,'params':[
      window_param(offset,4,64,['axis',0],write=write) for offset,write in ((64,True),(128,False))]}
    program,calls = fake_window_program(self,meta,lambda *args:self.fail('aliased kernel dispatched'))
    for shift in (0,4,12):
      with self.subTest(shift=shift), self.assertRaisesRegex(ValueError,'overlapping writable'):
        program(ctypes.addressof(storage),ctypes.addressof(storage)+shift)
    self.assertEqual(calls,[])
    self.assertEqual(list(storage),list(range(20)))

  def test_empty_dynamic_loop_does_not_dispatch(self):
    storage = (ctypes.c_uint32*1)(0xa5a5a5a5)
    meta = {'window':{'axes':[['arg',1]],'chunk':1},'size':192,'batch':16,'params':[
      window_param(64,4,4,0,write=True),
      {'offset':128,'size':4,'buffer_size':4,'scalar':True,'write':False,'base':0,'itemsize':4,'step':1,'bounds':[0,1]}]}
    program,calls = fake_window_program(self,meta,lambda *args:self.fail('empty loop dispatched'))
    self.assertEqual(program(ctypes.addressof(storage),0,wait=True),0)
    self.assertEqual(calls,[])
    self.assertEqual(storage[0],0xa5a5a5a5)

  def test_batched_clipped_strided_windows_preserve_gaps(self):
    count,step,n = 19,3,107
    payload = [0x7fc00001+i for i in range(n)]
    source = (ctypes.c_uint32*(n+2))(0xdeadbeef,*payload,0xdeadbeef)
    storage = (ctypes.c_uint32*(n+2))(*([0xa5a5a5a5]*(n+2)))
    # Each packet selects base and base+3. Some leading/trailing lanes lie outside
    # the backing storage; six-element spacing leaves observable untouched gaps.
    meta = {'window':{'axes':[count],'chunk':1},'size':192,'batch':16,'params':[
      window_param(64,8,n*4,['sub',['mul',['axis',0],6],3],write=True,step=step),
      window_param(128,8,n*4,['add',['mul',['axis',0],6],1],step=step)]}
    def execute(packet,coords,ends,bases): packet[64:72] = packet[128:136]
    program,calls = fake_window_program(self,meta,execute)
    program(ctypes.addressof(storage)+4,ctypes.addressof(source)+4)
    expected = [0xa5a5a5a5]*(n+2)
    for index in range(count):
      for lane in range(2):
        dest,src = index*6-3+lane*step,index*6+1+lane*step
        if 0 <= dest < n: expected[dest+1] = payload[src] if 0 <= src < n else 0
    self.assertEqual(list(storage),expected)
    self.assertEqual(list(source),[0xdeadbeef,*payload,0xdeadbeef])
    self.assertEqual([len(headers) for headers,_ in calls],[16,3])

  def test_readonly_parameter_aliases_can_share_a_batch(self):
    count = 19
    source = (ctypes.c_uint32*(count+1))(*range(count+1))
    storage = (ctypes.c_uint32*(count+2))(*([0xa5a5a5a5]*(count+2)))
    meta = {'window':{'axes':[count],'chunk':1},'size':256,'batch':16,'params':[
      window_param(offset,4,count*4,['axis',0],write=offset==64) for offset in (64,128,192)]}
    def execute(packet,coords,ends,bases):
      a,b = (struct.unpack_from('<I',packet,offset)[0] for offset in (128,192))
      struct.pack_into('<I',packet,64,a+b)
    program,calls = fake_window_program(self,meta,execute)
    for shift in (0,4):
      program(ctypes.addressof(storage)+4,ctypes.addressof(source),ctypes.addressof(source)+shift)
      self.assertEqual(list(storage),[0xa5a5a5a5,*[2*i+shift//4 for i in range(count)],0xa5a5a5a5])
    self.assertEqual([len(headers) for headers,_ in calls],[16,3]*2)
    self.assertEqual(list(source),list(range(count+1)))

  def test_no_axis_window_batches_one_active_packet(self):
    storage = (ctypes.c_uint32*3)(0xa5a5a5a5,99,0xa5a5a5a5)
    meta = {'window':{'axes':[],'chunk':1},'size':128,'batch':16,'params':[window_param(64,4,4,0,write=True)]}
    def execute(packet,coords,ends,bases):
      self.assertEqual((coords,ends,bases),((),(),(0,)))
      struct.pack_into('<I',packet,64,123)
    program,calls = fake_window_program(self,meta,execute)
    program(ctypes.addressof(storage)+4)
    self.assertEqual(list(storage),[0xa5a5a5a5,123,0xa5a5a5a5])
    self.assertEqual([len(headers) for headers,_ in calls],[1])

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
