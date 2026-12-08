import ctypes, json, math, pathlib, shutil, struct, subprocess, tempfile, unittest
from types import SimpleNamespace
from unittest.mock import patch
from tinygrad import Tensor, Context, dtypes
from tinygrad.codegen import do_to_program
from tinygrad.codegen.indexing import realize_xdna_reduction
from tinygrad.dtype import to_storage_scalar
from tinygrad.helpers import Target
from tinygrad.renderer import Compiler, TinyELF
from tinygrad.renderer.xdna import XDNARenderer
from tinygrad.renderer.xdna_gemm import gemm_layout, gemm_output_size, render_gemm, validate_gemm
from tinygrad.runtime.ops_xdna import XDNAProgram, gemm_output_tiles, pack_rectangle
from tinygrad.runtime.support.xdna import XDNA
from tinygrad.uop.ops import KernelInfo, Ops, UOp
from test.device.xdna import test_xdna


def renderer():
  ren = XDNARenderer.__new__(XDNARenderer)
  ren.target,ren.compiler = Target('XDNA',arch='aie2p'),Compiler()
  return ren


def lower(sink,emulated=''):
  with Context(EMULATED_DTYPES=emulated): return do_to_program(sink,renderer())


def elementwise(dtype,inputs,operation,count=256,emulated=''):
  out = UOp.param(0,dtype,(count,))
  params = [UOp.param(i+1,dt,(count,)) for i,dt in enumerate(inputs)]
  axis = UOp.range(count,0,dtype=dtypes.int32)
  value = operation(*(p.index(axis).load() for p in params))
  store = out.index(axis).store(value)
  return lower(UOp.sink(store.end(axis),arg=KernelInfo(optimized=True)),emulated)


class TestXDNABF16(unittest.TestCase):
  def compile_host(self,program):
    spec = json.loads(program.src[2].arg)
    self.assertNotIn('gemm',spec)
    return self.compile_source(spec['source'],program.src[0].arg.function_name,program.arg.params)

  def compile_source(self,source,name,params,cxx=False):
    compiler = shutil.which('clang')
    if compiler is None: self.skipTest('host Clang is required for generated C numeric tests')
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    root = pathlib.Path(directory.name)
    filename = 'kernel.cpp' if cxx else 'kernel.c'
    (root/filename).write_text(source)
    subprocess.run([compiler,'-O2','-shared','-fPIC','-ffreestanding','-fno-builtin','-ffp-contract=off',
                    str(root/filename),'-o',str(root/'kernel.so')],check=True,capture_output=True)
    library = ctypes.CDLL(str(root/'kernel.so'))
    function = getattr(library,name)
    function.argtypes,function.restype = [ctypes.c_void_p]*len(params),None
    self.assertEqual([p.arg.slot for p in params],list(range(len(params))))
    return function

  def test_tensor_lowering_selects_only_explicit_widened_bf16_gemm(self):
    for case in ('before','after','output_bf16','mixed','float32','emulated'):
      with self.subTest(case=case), patch.object(XDNA,'__init__',side_effect=AssertionError('NPU must not open')):
        with Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0,EMULATED_DTYPES='bfloat16' if case == 'emulated' else ''):
          a = Tensor.empty(5,129,device='XDNA',dtype=dtypes.float32 if case == 'float32' else dtypes.bfloat16)
          b = Tensor.empty(129,67,device='XDNA',dtype=dtypes.float32 if case in ('float32','mixed') else dtypes.bfloat16)
          if case == 'output_bf16': result = a.matmul(b)
          elif case == 'after': result = a.matmul(b,dtype=dtypes.float32)
          else: result = a.float().matmul(b.float(),dtype=dtypes.float32)
          programs = [do_to_program(call.src[0],renderer()) for call in result.schedule_linear().src
                      if call.op is Ops.CALL and call.src[0].op is Ops.SINK]
          specs = [json.loads(program.src[2].arg) for program in programs]
        self.assertTrue(programs)
        typed = [spec for spec in specs if spec.get('gemm',{}).get('input_dtype') == 'bfloat16']
        self.assertEqual(len(typed),int(case == 'before'))
        if case == 'before':
          gemm = next(program for program,spec in zip(programs,specs) if 'gemm' in spec)
          self.assertEqual([p.dtype for p in gemm.arg.params],[dtypes.float32,dtypes.bfloat16,dtypes.bfloat16])
          # An output copy is permitted; no separate input widening kernel is.
          for program,spec in zip(programs,specs):
            if 'gemm' not in spec: self.assertNotIn(dtypes.bfloat16,[p.dtype for p in program.arg.params])
          self.assertEqual(typed[0]['gemm']['shape'],[5,67,129])
        if case == 'emulated': self.assertNotIn(dtypes.bfloat16,[p.dtype for program in programs for p in program.arg.params])
        if case == 'float32': self.assertTrue(any('gemm' in spec for spec in specs))

  def test_residual_decode_shares_one_weight_tile_and_merges_contiguous_rows(self):
    from examples.xdna_llm import BF16Linear
    with Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0):
      x = Tensor.empty(1,1,576,device='XDNA')
      w = Tensor.empty(49152,576,device='XDNA',dtype=dtypes.bfloat16)
      result = BF16Linear(w,residual=True)(x)
      specs = [json.loads(do_to_program(call.src[0],renderer()).src[2].arg) for call in result.schedule_linear().src
               if call.op is Ops.CALL and call.src[0].op is Ops.SINK]
    self.assertEqual([(g['shape'],g['input_dtype'],g['tile_k'],g['compute_tiles']) for spec in specs if (g:=spec.get('gemm'))],
                     [([3,49152,576],'bfloat16',192,2)])
    self.assertFalse(any(s.get('window',{}).get('chunk') == 1 and s['window']['axes'] == [49152] for s in specs))

  def test_realize_map_peels_only_explicit_bf16_widening(self):
    with Context(DEV='XDNA::aie2p',ALLOW_DEVICE_USAGE=0):
      a = Tensor.empty(16,device='XDNA',dtype=dtypes.bfloat16)
      h = Tensor.empty(16,device='XDNA',dtype=dtypes.float16)
      bf16_transform = a+1
      for operand,materialized in ((bf16_transform.float(),bf16_transform.uop.base),
                                   ((a.float()+1),(a.float()+1).uop.base),(h.float(),h.float().uop.base)):
        reduction = next(u for u in (operand*a.float()).sum(dtype=dtypes.float32).uop.toposort() if u.op is Ops.REDUCE)
        ctx = SimpleNamespace(realize_map={},non_removable={})
        realize_xdna_reduction(ctx,reduction)
        self.assertIn(materialized,ctx.realize_map)
        self.assertIn(materialized,ctx.non_removable)
        self.assertIn(reduction,ctx.realize_map)
        if operand.uop.op is Ops.CAST and operand.uop.src[0].dtype == dtypes.bfloat16:
          self.assertNotIn(operand.uop,ctx.realize_map)

  def test_all_bf16_storage_words_widen_exactly(self):
    count = 256
    program = elementwise(dtypes.float32,[dtypes.bfloat16],lambda x:x.cast(dtypes.float32),count)
    self.assertIn(dtypes.bfloat16,[p.dtype for p in program.arg.params])
    function = self.compile_host(program)
    source = (ctypes.c_uint16*65536)(*range(65536))
    output = (ctypes.c_uint32*65536)()
    for offset in range(0,65536,count): function(ctypes.byref(output,offset*4),ctypes.byref(source,offset*2))
    self.assertEqual(list(output),[word<<16 for word in range(65536)])

  def test_float32_narrowing_ties_boundaries_and_nan_payloads(self):
    count = 256
    function = self.compile_host(elementwise(dtypes.bfloat16,[dtypes.float32],lambda x:x.cast(dtypes.bfloat16),count))
    # Every high word is exercised around a halfway boundary, including both
    # signs, subnormal/normal boundaries, overflow, infinities, and NaNs.
    words = [(high<<16)|low for high in range(65536) for low in (0,0x7fff,0x8000,0x8001,0xffff)]
    expected = []
    for word in words:
      high,low = word>>16,word&0xffff
      if word&0x7fffffff > 0x7f800000: expected.append(high | int(low != 0))
      else: expected.append((high+int(low > 0x8000 or (low == 0x8000 and high&1)))&0xffff)
    source,output = (ctypes.c_uint32*len(words))(*words),(ctypes.c_uint16*len(words))()
    for offset in range(0,len(words),count): function(ctypes.byref(output,offset*2),ctypes.byref(source,offset*4))
    self.assertEqual(list(output),expected)

  def test_bitcasts_and_where_preserve_storage_payloads(self):
    words = [0,0x8000,1,0x8001,0x3f80,0xbf80,0x7f80,0xff80,0x7f81,0x7fc1,0xff81,0xffff]
    n = len(words)
    source = (ctypes.c_uint16*n)(*words)
    output = (ctypes.c_uint16*n)()
    for dt_in,dt_out in ((dtypes.bfloat16,dtypes.uint16),(dtypes.uint16,dtypes.bfloat16)):
      function = self.compile_host(elementwise(dt_out,[dt_in],lambda x:x.bitcast(dt_out),n))
      function(output,source)
      self.assertEqual(list(output),words)
    other = (ctypes.c_uint16*n)(*reversed(words))
    mask = (ctypes.c_uint8*n)(*[i%2 for i in range(n)])
    function = self.compile_host(elementwise(dtypes.bfloat16,[dtypes.bool,dtypes.bfloat16,dtypes.bfloat16],lambda c,x,y:c.where(x,y),n))
    function(output,mask,source,other)
    self.assertEqual(list(output),[words[i] if i%2 else words[-i-1] for i in range(n)])

  def test_numeric_comparison_and_integer_casts_use_float_values(self):
    words = [0,0x8000,0x3f80,0xbf80,0x3fc0,0xbfc0,0x4000,0xc000]
    n = len(words)
    values = [struct.unpack('<f',struct.pack('<I',word<<16))[0] for word in words]
    source = (ctypes.c_uint16*n)(*words)
    for dtype,ctype,operation,expected in (
      (dtypes.bool,ctypes.c_uint8,lambda x:x<0,[v<0 for v in values]),
      (dtypes.bool,ctypes.c_uint8,lambda x:x.cast(dtypes.bool),[bool(v) for v in values]),
      (dtypes.int32,ctypes.c_int32,lambda x:x.cast(dtypes.int32),[int(v) for v in values])):
      with self.subTest(dtype=dtype,expected=expected):
        output = (ctype*n)()
        function = self.compile_host(elementwise(dtype,[dtypes.bfloat16],operation,n))
        function(output,source)
        self.assertEqual(list(output),expected)

  def test_bf16_arithmetic_rounds_before_later_float_cast(self):
    words = [0x3f81,0x3f83,0x3f87,0x3fc1,0xbf81,0x4001,0x0080,0x8080]
    n = len(words)
    function = self.compile_host(elementwise(dtypes.float32,[dtypes.bfloat16],lambda x:(x*x).cast(dtypes.float32),n))
    source,output = (ctypes.c_uint16*n)(*words),(ctypes.c_uint32*n)()
    function(output,source)
    expected = []
    for word in words:
      value = struct.unpack('<f',struct.pack('<I',word<<16))[0]
      expected.append(to_storage_scalar(value*value,dtypes.bfloat16)<<16)
    self.assertEqual(list(output),expected)

  def test_bf16_constants_use_storage_words(self):
    values = [-0.0,0.0,1.5,-2.25,math.inf,-math.inf,math.nan,2**-133,1+2**-8,1+3*2**-8]
    out = UOp.param(0,dtypes.bfloat16,(len(values),))
    stores = [out.index(i).store(UOp.const(value,dtypes.bfloat16)) for i,value in enumerate(values)]
    function = self.compile_host(lower(UOp.sink(*stores,arg=KernelInfo(optimized=True))))
    output = (ctypes.c_uint16*len(values))()
    function(output)
    self.assertEqual(list(output),[to_storage_scalar(value,dtypes.bfloat16) for value in values])

  def test_forced_emulation_keeps_legacy_subnormal_flush(self):
    words = [0x0001,0x007f,0x0080,0x8001,0x807f,0x8080]
    source,output = (ctypes.c_uint16*len(words))(*words),(ctypes.c_uint32*len(words))()
    program = elementwise(dtypes.float32,[dtypes.bfloat16],lambda x:x.cast(dtypes.float32),len(words),emulated='bfloat16')
    self.assertNotIn(dtypes.bfloat16,[p.dtype for p in program.arg.params])
    self.compile_host(program)(output,source)
    self.assertEqual(list(output),[0,0,0x00800000,0x80000000,0x80000000,0x80800000])

  def test_integer_and_emulated_half_casts_keep_the_float32_intermediate(self):
    integers = [0,1,-1,257,259,65535,2**31-1,-2**31]
    source,output = (ctypes.c_int32*len(integers))(*integers),(ctypes.c_uint16*len(integers))()
    self.compile_host(elementwise(dtypes.bfloat16,[dtypes.int32],lambda x:x.cast(dtypes.bfloat16),len(integers)))(output,source)
    self.assertEqual(list(output),[to_storage_scalar(value,dtypes.bfloat16) for value in integers])
    # Half remains emulated: its subnormal loads/stores keep the pre-existing
    # flush behavior even though the BF16 side now preserves its storage bits.
    cases = ((dtypes.float16,dtypes.bfloat16,[0,0x8000,1,0x8001,0x0400,0x3e00,0xc100],
                                           [0,0x8000,0,0x8000,0x3880,0x3fc0,0xc020]),
             (dtypes.bfloat16,dtypes.float16,[0,0x8000,0x3780,0xb780,0x3880,0x3fc0,0xc020],
                                           [0,0x8000,0,0x8000,0x0400,0x3e00,0xc100]))
    for dt_in,dt_out,words,expected in cases:
      with self.subTest(source=dt_in,destination=dt_out):
        source,output = (ctypes.c_uint16*len(words))(*words),(ctypes.c_uint16*len(words))()
        program = elementwise(dt_out,[dt_in],lambda x:x.cast(dt_out),len(words))
        self.assertNotIn(dtypes.float16,[p.dtype for p in program.arg.params])
        self.compile_host(program)(output,source)
        self.assertEqual(list(output),expected)

  def test_bf16_nan_and_infinity_comparisons_are_numeric(self):
    words = [0,0x8000,0x7f80,0xff80,0x7f81,0xffc1,0x3f80,0xbf80]
    values = [struct.unpack('<f',struct.pack('<I',word<<16))[0] for word in words]
    source,output = (ctypes.c_uint16*len(words))(*words),(ctypes.c_uint8*len(words))()
    for operation,expected in ((lambda x:x<0,[value<0 for value in values]),
                               (lambda x:x.eq(x),[value==value for value in values]),
                               (lambda x:x.cast(dtypes.bool),[bool(value) for value in values])):
      self.compile_host(elementwise(dtypes.bool,[dtypes.bfloat16],operation,len(words)))(output,source)
      self.assertEqual(list(output),expected)

  def test_vector_cast_lanes_and_shared_unsigned_storage_typedefs(self):
    ren = renderer()
    ren.tiling,ren.windowing = None,None
    out,inp,back = [UOp.param(i,dtype,(4,)) for i,dtype in enumerate((dtypes.float32,dtypes.bfloat16,dtypes.uint16))]
    values = UOp.stack(*(inp.index(i).load() for i in range(4)))
    widened,narrowed = values.cast(dtypes.float32),values.cast(dtypes.float32).cast(dtypes.bfloat16)
    # Exercise retained vector CASTs directly: ordinary scheduling may scalarize
    # them, while hand-written kernels can still reach the renderer with lanes.
    kernel = [f'{ren.render_type(values)} v = ({ren.render_type(values)}){{inp[0],inp[1],inp[2],inp[3]}};',
              f'{ren.render_type(widened)} f = {ren.render_cast(widened,"v")};',
              f'{ren.render_type(narrowed)} b = {ren.render_cast(narrowed,"f")};',
              *[f'out[{i}] = f[{i}]; back[{i}] = b[{i}];' for i in range(4)]]
    spec = json.loads(ren.render_kernel('test',kernel,[('out',(out,True)),('inp',(inp,False)),('back',(back,True))],
                                      [out,inp,back,values,widened,narrowed,values.bitcast(dtypes.uint16)]))
    function = self.compile_source(spec['source'],'test',[out,inp,back])
    words = [0x8000,0x0001,0x3fc1,0x7f81]
    source,output,roundtrip = (ctypes.c_uint16*4)(*words),(ctypes.c_uint32*4)(),(ctypes.c_uint16*4)()
    function(output,source,roundtrip)
    self.assertEqual(list(output),[word<<16 for word in words])
    self.assertEqual(list(roundtrip),words)

  def test_two_byte_rectangle_packing_preserves_bits_and_gaps(self):
    for rows,cols,rs,cs,pitch in ((3,5,5,1,5),(3,5,13,1,7),(3,5,1,7,7),(3,5,13,2,7),(3,5,3,0,7),(3,5,0,2,7),(3,5,0,0,7)):
      with self.subTest(layout=(rows,cols,rs,cs,pitch)):
        words = [((i*257)^0xff81)&0xffff for i in range((rows-1)*rs+(cols-1)*cs+1)]
        source_bytes = b'abc'+struct.pack('<'+'H'*len(words),*words)+b'tail'
        source = (ctypes.c_ubyte*len(source_bytes)).from_buffer_copy(source_bytes)
        packet = bytearray(b'\xa5'*(3+rows*pitch*2+13))
        expected = packet.copy()
        for row in range(rows):
          for col in range(cols): struct.pack_into('<H',expected,3+(row*pitch+col)*2,words[row*rs+col*cs])
        pack_rectangle(packet,3,ctypes.addressof(source)+3,rows,cols,rs,cs,pitch,itemsize=2)
        self.assertEqual(packet,expected)
        self.assertEqual(bytes(source),source_bytes)

  def test_bf16_panels_reuse_one_transpose_across_output_rows(self):
    import numpy as np
    m,n,k = 9,69,195
    g = {'shape':[m,n,k],'input_dtype':'bfloat16','strides':[[k+2,1],[1,k]],'bases':[7,3],'compute_tiles':2}
    # Both the host address and the two nonzero GEMM bases are independent offsets.
    storage = bytearray([0xa7])*(1+2*(3+n*k)+11)
    address = ctypes.addressof(ctypes.c_char.from_buffer(storage))+1
    weights = np.ndarray((n,k),np.uint16,storage,offset=1+2*3)
    rng = np.random.default_rng(43)
    original_read = ctypes.string_at
    expected_reads = [(address+2*(3+c*k),2*min(32,n-c)*k) for c in range(0,n,32)]
    for _ in range(2):
      weights[:] = rng.integers(0,65536,weights.shape,dtype=np.uint16)
      weights[0,:6] = [0,0x8000,1,0x7f80,0xff81,0x7fc1]
      before = bytes(storage)
      def checked_read(ptr,size):
        self.assertIn((ptr,size),expected_reads)
        return original_read(ptr,size)
      with Context(XDNA_BF16_PANELS=1), patch('tinygrad.runtime.ops_xdna.ctypes.string_at',side_effect=checked_read) as read:
        seen = []
        for row,rows,abase,bbase,columns in gemm_output_tiles(g,None,address,4,32,192):
          self.assertEqual((rows,abase,bbase),(min(4,m-row),7+row*(k+2),3))
          for lane,col,cols,panel in columns:
            seen.append((row,lane,col))
            expected = np.zeros((k,32),np.uint16)
            expected[:,:cols] = weights[col:col+cols].T
            self.assertEqual(bytes(panel),expected.tobytes())
        self.assertEqual([call.args for call in read.call_args_list],expected_reads)
      self.assertCountEqual(seen,[(r,c//32%2,c) for r in range(0,m,4) for c in range(0,n,32)])
      self.assertEqual(bytes(storage),before)

  def test_bf16_panel_fallbacks(self):
    for label,k,strides,axes,enabled in (('disabled',576,[1,576],None,0),('short K',64,[1,64],None,1),
                                         ('row major',576,[67,1],None,1),('padded columns',576,[1,577],None,1),
                                         ('split K',576,[1,576],[[3,192,192],[192,1,1]],1),('scratch limit',2049,[1,2049],None,1)):
      g = {'shape':[5,67,k],'input_dtype':'bfloat16','strides':[[k,1],strides],'bases':[0,0],'compute_tiles':2}
      if axes is not None: g['k_axes'] = axes
      with self.subTest(layout=label), Context(XDNA_BF16_PANELS=enabled):
        with patch('tinygrad.runtime.ops_xdna.pack_bf16_panel',side_effect=AssertionError): tiles = list(gemm_output_tiles(g,None,0,4,32,min(192,k)))
        self.assertEqual([(r,cols[0][1]) for r,_,_,_,cols in tiles],[(0,0),(0,64),(4,0),(4,64)])
        self.assertTrue(all(panel is None for *_,cols in tiles for *_,panel in cols))

  def test_split_bf16_gemm_runtime_to_compiled_scalar_packets(self):
    for compact,tiles in ((False,1),(True,1),(True,2)):
      with self.subTest(compact=compact,tiles=tiles): self.check_split_bf16_packets(compact,tiles)

  def check_split_bf16_packets(self, compact, tiles):
    import numpy as np
    m,n,k,segments,depth = 5,67,135,5,27
    shape = [m,n,k]
    size = gemm_layout(shape,2)[-1]
    meta = {'gemm':{'shape':shape,'roles':[1,2,0],'strides':[[depth,1],[1,k]],'bases':[0,0],
                    'k_axes':[[segments,m*depth,depth],[depth,1,1]],'input_dtype':'bfloat16'},
            'params':[{'buffer_size':count*width,'scalar':False,'write':i == 0}
                      for i,(count,width) in enumerate(((m*n,4),(m*k,2),(k*n,2)))],
            'size':size,'batch':16}
    if compact: meta['output_size'] = gemm_output_size(shape)
    if tiles == 2: meta['gemm']['compute_tiles'] = tiles
    output_size = meta.get('output_size',size)
    validate_gemm(meta)
    source = json.loads(render_gemm(meta,native_bf16=False))['source']
    params = [UOp.param(i,dtypes.uint8,(16*s,)) for i,s in enumerate((size,output_size))]
    kernels = [self.compile_source(source,'tinygrad_kernel',params,cxx=True) for _ in range(tiles)]
    class Packet:
      def __init__(self, length): self.data = bytearray(length)
      def write(self,data):
        if len(data) > len(self.data): raise AssertionError('packet write outside allocation')
        self.data[:len(data)] = data
      def read(self,length):
        if length > len(self.data): raise AssertionError('packet read outside allocation')
        return bytes(self.data[:length])
    dev = SimpleNamespace(batch_in=Packet(16*size),batch_out=Packet(16*size),packet_out=Packet(16*output_size))
    out = dev.packet_out if compact else dev.batch_out
    submissions = []
    def run(buffers,timeout_ms):
      self.assertEqual(buffers,[dev.batch_in,out])
      self.assertEqual(timeout_ms,321)
      self.assertEqual(out.data,bytearray(b'\xa5')*(16*output_size))
      before = bytes(dev.batch_in.data)
      src = ctypes.addressof((ctypes.c_ubyte*len(dev.batch_in.data)).from_buffer(dev.batch_in.data))
      dst = ctypes.addressof((ctypes.c_ubyte*len(out.data)).from_buffer(out.data))
      headers = []
      for slot in range(16):
        header = struct.unpack_from('<4I',dev.batch_in.data,slot*size)
        headers.append(header)
        if header == (0,0,0,0): self.assertEqual(dev.batch_in.data[slot*size:(slot+1)*size],bytes(size))
        kernels[slot//(16//tiles)](src+slot*size,dst+slot*output_size)
      self.assertEqual(bytes(dev.batch_in.data),before)
      submissions.append(headers)
    dev.raw = SimpleNamespace(run=run)
    program = SimpleNamespace(meta=meta,dev=dev)
    rng = np.random.default_rng(719)
    # Reuse the actual host addresses and C kernel's static accumulator on the
    # second invocation. Only the new reset headers can discard prior sums.
    a_store = (ctypes.c_ubyte*(3+m*k*2+13))()
    b_store = (ctypes.c_ubyte*(5+k*n*2+11))()
    c_store = (ctypes.c_ubyte*(7+m*n*4+9))()
    idle = (0,0,0,0)
    per_tile = 16//tiles
    streams = [[] for _ in range(tiles)]
    for rows in (4,1):
      for first in range(0,n,32*tiles):
        for lane in range(tiles):
          cols = min(32,n-first-32*lane)
          streams[lane].extend((rows,cols,depth,int(seg==0)) if cols>0 else idle for seg in range(segments))
    for headers in streams: headers.extend([idle]*(-len(headers)%per_tile))
    expected_batches = [[h for stream in streams for h in stream[at:at+per_tile]] for at in range(0,len(streams[0]),per_tile)]
    for iteration in range(2):
      a_bits,b_bits = [(rng.standard_normal(shape).astype(np.float32).view(np.uint32)>>16).astype(np.uint16)
                      for shape in ((m,k),(k,n))]
      a,b = [(words.astype(np.uint32)<<16).view(np.float32) for words in (a_bits,b_bits)]
      a_bytes = b'\xa7'*3+a_bits.reshape(m,segments,depth).transpose(1,0,2).copy().tobytes()+b'\xa7'*13
      b_bytes = b'\xb7'*5+b_bits.T.copy().tobytes()+b'\xb7'*11
      ctypes.memmove(ctypes.addressof(a_store),a_bytes,len(a_bytes))
      ctypes.memmove(ctypes.addressof(b_store),b_bytes,len(b_bytes))
      ctypes.memset(ctypes.addressof(c_store),0xa5,len(c_store))
      elapsed = XDNAProgram._gemm(program,(ctypes.addressof(c_store)+7,ctypes.addressof(a_store)+3,ctypes.addressof(b_store)+5),True,321)
      self.assertGreaterEqual(elapsed,0)
      # A widened-BF16 CPU dot is independent of packet boundaries. The explicit
      # K-order reference also verifies continuation without allowing reassociation.
      expected = np.zeros((m,n),dtype=np.float32)
      for index in range(k): expected += a[:,index,None]*b[None,index,:]
      actual = np.frombuffer(bytes(c_store)[7:-9],dtype=np.float32).reshape(m,n)
      np.testing.assert_array_equal(actual,expected)
      np.testing.assert_allclose(actual,a@b,rtol=3e-4,atol=2e-4)
      self.assertEqual(bytes(a_store),a_bytes)
      self.assertEqual(bytes(b_store),b_bytes)
      self.assertEqual(bytes(c_store)[:7],b'\xa5'*7)
      self.assertEqual(bytes(c_store)[-9:],b'\xa5'*9)
      self.assertEqual(submissions[iteration*len(expected_batches):],expected_batches)

  def test_bf16_gemm_rejects_unsigned_storage_signatures(self):
    with Context(DEV='CPU'):
      a,b = Tensor.empty(5,129,device='CPU',dtype=dtypes.bfloat16),Tensor.empty(129,67,device='CPU',dtype=dtypes.bfloat16)
      program = lower(a.float().matmul(b.float(),dtype=dtypes.float32).schedule_linear().src[-1].src[0])
    spec = json.loads(program.src[2].arg)
    self.assertEqual(spec['gemm']['input_dtype'],'bfloat16')
    lib = test_xdna.TestXDNACompilerContract.executable({key:value for key,value in spec.items() if key != 'source'})
    signature = tuple((p.arg.name,p.addrspace,p.dtype,p.shape) for p in program.arg.params)
    obj = TinyELF(lib,'bf16_gemm',renderer().target,signature)
    XDNAProgram(SimpleNamespace(),obj)
    for index in range(3):
      wrong = list(signature)
      name,space,dtype,shape = wrong[index]
      wrong[index] = name,space,dtypes.uint16 if dtype == dtypes.bfloat16 else dtypes.uint32,shape
      with self.subTest(index=index), self.assertRaisesRegex(ValueError,'dtype'):
        XDNAProgram(SimpleNamespace(),TinyELF(lib,'bf16_gemm',renderer().target,tuple(wrong)))

if __name__ == '__main__': unittest.main()
