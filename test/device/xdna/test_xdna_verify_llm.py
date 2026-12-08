import copy, ctypes, hashlib, json, pathlib, tempfile, threading, unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from tinygrad import dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.runtime.ops_xdna import XDNAPointer, XDNAProgram
from extra.xdna.verify_llm import GemmVerifier, logit_comparison, snapshot_gemm

def make_program(a,b,c,shape,strides=None,bases=(0,0),axes=None,roles=(0,1,2),bf16=False):
  # Hand-built ABI fixture: no renderer matcher or production staging helpers.
  m,n,k = shape
  itemsize = 2 if bf16 else 4
  tm,tn,tk = min(4,m),min(32,n),min(64,k)
  def align(size): return (size+63)//64*64
  size = align(max(align(64+tm*tk*itemsize)+tk*tn*itemsize,tm*tn*4))
  storage = [None]*3
  for role,buffer in zip(roles,(a,b,c)): storage[role] = buffer
  gemm = {'shape':list(shape),'roles':list(roles),'strides':strides or [[k,1],[n,1]],'bases':list(bases)}
  if bf16: gemm['input_dtype'] = 'bfloat16'
  if axes is not None: gemm['k_axes'] = axes
  program = XDNAProgram.__new__(XDNAProgram)
  program.meta = {'gemm':gemm,'params':[{'buffer_size':buffer.nbytes,'scalar':False,'write':i==roles[2]}
                                     for i,buffer in enumerate(storage)],'size':size,'batch':16}
  program.signature = tuple((f'p{i}',AddrSpace.GLOBAL,dtypes.float32 if i==roles[2] or not bf16 else dtypes.bfloat16,(buffer.size,))
                            for i,buffer in enumerate(storage))
  program.pdi,program.instructions = b'cpu-test-pdi',b'\0'*4
  program.dev = SimpleNamespace(raw=SimpleNamespace(check_open=Mock(),lock=threading.RLock()))
  return program,tuple(buffer.ctypes.data for buffer in storage)

class TestXDNAGemmSnapshot(unittest.TestCase):
  def test_transposed_inputs_bases_pointer_views_and_permuted_roles(self):
    a = np.arange(8,dtype=np.float32).reshape(2,4)+0.25
    b = np.arange(12,dtype=np.float32).reshape(4,3)-1
    # The argument itself points inside an allocation; metadata bases remain
    # relative to that argument, rather than the original allocation's address.
    full_a = np.concatenate((np.array([101,102,103],dtype=np.float32),a.T.ravel(),np.array([104],dtype=np.float32)))
    astorage = full_a[1:]
    bstorage = np.concatenate((np.array([201,202,203],dtype=np.float32),b.T.ravel(),np.array([204],dtype=np.float32)))
    output = np.zeros((2,3),dtype=np.float32)
    program,args = make_program(astorage,bstorage,output,(2,3,4),[[1,2],[1,4]],bases=(2,3),roles=(2,0,1))
    bo = SimpleNamespace(handle=1,size=full_a.nbytes,device=program.dev.raw)
    ptr = XDNAPointer(args[2],bo,astorage.nbytes,4)
    args = (*args[:2],ptr)
    result = snapshot_gemm(program,args)
    np.testing.assert_array_equal(result.a,a)
    np.testing.assert_array_equal(result.b,b)
    self.assertEqual(result.output_address,output.ctypes.data)
    self.assertEqual(result.output_size,output.nbytes)
    self.assertEqual(result.input_hashes,{'a':hashlib.sha256(astorage.tobytes()).hexdigest(),
                                         'b':hashlib.sha256(bstorage.tobytes()).hexdigest()})
    with self.assertRaisesRegex(ValueError,'live XDNA view'): snapshot_gemm(program,(*args[:2],XDNAPointer(ptr,bo,4,4)))

  def test_nested_axes_preserve_lexical_k_order_and_broadcast_strides(self):
    astorage = np.full(17,-99,dtype=np.float32)
    bstorage = np.arange(9,dtype=np.float32)+10
    expected_a,expected_b = np.empty((2,6),dtype=np.float32),np.empty((6,3),dtype=np.float32)
    for outer in range(2):
      for inner in range(3):
        k = outer*3+inner
        for row in range(2):
          astorage[2+outer*6+row*3+inner] = expected_a[row,k] = 100*row+10*outer+inner
        for col in range(3): expected_b[k,col] = bstorage[1+4*outer+col]
    output = np.zeros((2,3),dtype=np.float32)
    program,args = make_program(astorage,bstorage,output,(2,3,6),[[3,1],[0,1]],bases=(2,1),
                               axes=[[2,6,4],[3,1,0]],roles=(1,2,0))
    result = snapshot_gemm(program,args)
    np.testing.assert_array_equal(result.a,expected_a)
    np.testing.assert_array_equal(result.b,expected_b)
    a,b = np.array([2,3],dtype=np.float32),np.array([4,5],dtype=np.float32)
    program,args = make_program(a,b,np.zeros((3,4),dtype=np.float32),(3,4,2),[[0,1],[1,0]])
    result = snapshot_gemm(program,args)
    np.testing.assert_array_equal(result.a,np.tile(a,(3,1)))
    np.testing.assert_array_equal(result.b,np.tile(b[:,None],(1,4)))

  def test_bf16_bits_are_widened_exactly_and_snapshot_owns_its_inputs(self):
    a = np.array([0x8000,0x0001,0x7fc1,0x3f80,0xbf81,0x7f80],dtype=np.uint16)
    b = np.array([0x3f00,0x8001,0x7f81,0x4000,0xbf80,0xff80],dtype=np.uint16)
    output = np.zeros((2,2),dtype=np.float32)
    program,args = make_program(a,b,output,(2,2,3),bf16=True)
    result = snapshot_gemm(program,args)
    expected_a,expected_b = a.astype(np.uint32)<<16,b.astype(np.uint32)<<16
    np.testing.assert_array_equal(result.a.view(np.uint32),expected_a.reshape(2,3))
    np.testing.assert_array_equal(result.b.view(np.uint32),expected_b.reshape(3,2))
    a.fill(0)
    b.fill(0)
    np.testing.assert_array_equal(result.a.view(np.uint32),expected_a.reshape(2,3))
    np.testing.assert_array_equal(result.b.view(np.uint32),expected_b.reshape(3,2))
    fresh = snapshot_gemm(program,args)
    self.assertNotEqual(result.input_hashes,fresh.input_hashes)
    np.testing.assert_array_equal(fresh.a,0)

  def test_all_metadata_signature_and_pointer_bounds_are_checked_before_reads(self):
    a,b,c = np.ones(6,dtype=np.float32),np.ones(6,dtype=np.float32),np.zeros(4,dtype=np.float32)
    original,args = make_program(a,b,c,(2,2,3))
    cases = ('negative_stride','outside_base','wrong_k_product','output_size','signature_count','signature_dtype',
             'signature_space','signature_size','null','negative_pointer','bool_pointer','pointer_overflow','writable_alias')
    for kind in cases:
      with self.subTest(kind=kind):
        program = SimpleNamespace(meta=copy.deepcopy(original.meta),signature=original.signature)
        addresses = list(args)
        if kind=='negative_stride': program.meta['gemm']['strides'][0][0] = -1
        elif kind=='outside_base': program.meta['gemm']['bases'][1] = b.size
        elif kind=='wrong_k_product': program.meta['gemm']['k_axes'] = [[2,1,2]]
        elif kind=='output_size': program.meta['params'][2]['buffer_size'] += 4
        elif kind=='signature_count': program.signature = program.signature[:2]
        elif kind.startswith('signature_'):
          sig = list(program.signature)
          name,space,dtype,shape = sig[2]
          if kind=='signature_dtype': dtype = dtypes.int32
          elif kind=='signature_space': space = AddrSpace.ALU
          else: shape = (5,)
          sig[2] = name,space,dtype,shape
          program.signature = tuple(sig)
        else:
          addresses[2] = {'null':0,'negative_pointer':-1,'bool_pointer':True,'writable_alias':args[0],
                          'pointer_overflow':(1<<(ctypes.sizeof(ctypes.c_void_p)*8))-1}[kind]
        with patch('extra.xdna.verify_llm.ctypes.string_at',side_effect=AssertionError('read before validation')):
          with self.assertRaises(ValueError): snapshot_gemm(program,tuple(addresses))

  def test_read_only_inputs_may_alias(self):
    shared = np.array([1,2,3,4],dtype=np.float32)
    output = np.zeros((2,2),dtype=np.float32)
    program,args = make_program(shared,shared,output,(2,2,2))
    result = snapshot_gemm(program,args)
    np.testing.assert_array_equal(result.a,shared.reshape(2,2))
    np.testing.assert_array_equal(result.b,shared.reshape(2,2))

class TestXDNAGemmVerifier(unittest.TestCase):
  def setUp(self):
    self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.a = np.array([[1,2,3],[4,5,6]],dtype=np.float32)
    self.b = np.array([[2,1,0,1],[0,3,2,1],[4,2,1,1]],dtype=np.float32)
    self.c = np.zeros((2,4),dtype=np.float32)
    self.program,self.args = make_program(self.a,self.b,self.c,(2,4,3))
    self.expected = self.a@self.b
    self.path = self.root/'report.json'
    self.verifier = GemmVerifier(self.path,{'test':'cpu'})

  def test_passing_call_preserves_result_and_arguments_and_records_phase(self):
    calls = []
    def original(program,*args,**kwargs):
      calls.append((program,args,kwargs))
      self.c[:] = self.expected
      return 17.5
    with patch.object(XDNAProgram,'__call__',original):
      with self.verifier.phase('prefill',position=0):
        self.assertEqual(self.program(*self.args,wait=False,timeout=1234),17.5)
      self.assertIs(XDNAProgram.__call__,original)
    self.assertEqual(calls,[(self.program,self.args,{'wait':False,'timeout':1234})])
    phase = json.loads(self.path.read_text())['phases'][0]
    self.assertEqual((phase['name'],phase['status']),('prefill','ok'))
    self.assertEqual(len(phase['gemms']),1)
    record = phase['gemms'][0]
    self.assertEqual(record['status'],'passed')
    self.assertEqual(record['shape_mnk'],[2,4,3])
    self.assertEqual(record['input_dtype'],'float32')
    self.assertEqual(record['max_abs_error'],0)
    self.assertEqual(record['mismatches'],0)
    self.assertEqual(record['input_hashes']['a'],hashlib.sha256(self.a.tobytes()).hexdigest())

  def test_numerical_failure_is_saved_and_hook_restored(self):
    def original(program,*args,**kwargs): self.c[:] = self.expected+1
    with patch.object(XDNAProgram,'__call__',original):
      with self.assertRaises(AssertionError),self.verifier.phase('bad'):
        self.program(*self.args)
      self.assertIs(XDNAProgram.__call__,original)
    phase = json.loads(self.path.read_text())['phases'][0]
    self.assertEqual(phase['status'],'error')
    self.assertEqual(phase['gemms'][0]['status'],'failed')
    self.assertEqual(phase['gemms'][0]['mismatches'],8)
    with np.load(phase['gemms'][0]['failure_capture'],allow_pickle=False) as captured:
      np.testing.assert_array_equal(captured['a'],self.a)
      np.testing.assert_array_equal(captured['b'],self.b)
      np.testing.assert_array_equal(captured['actual'],self.expected+1)
      np.testing.assert_array_equal(captured['expected'],self.expected)
      self.assertEqual(captured['raw_a'].tobytes(),self.a.tobytes())
      self.assertEqual(captured['raw_b'].tobytes(),self.b.tobytes())
      self.assertEqual(captured['pdi'].tobytes(),self.program.pdi)
      self.assertEqual(captured['instructions'].tobytes(),self.program.instructions)
      self.assertEqual(json.loads(captured['metadata'].item()),self.program.meta)

  def test_failed_capture_does_not_mask_the_numerical_failure(self):
    def original(program,*args,**kwargs): self.c[:] = self.expected+1
    with patch.object(XDNAProgram,'__call__',original),patch('extra.xdna.verify_llm.np.savez',side_effect=OSError('capture disk full')):
      with self.assertRaises(AssertionError) as raised,self.verifier.phase('capture_failure'):
        self.program(*self.args)
      self.assertIs(XDNAProgram.__call__,original)
    self.assertIn('failed exact-input comparison',str(raised.exception))
    self.assertTrue(any('capture disk full' in note for note in raised.exception.__notes__))
    entry = json.loads(self.path.read_text())['phases'][0]['gemms'][0]
    self.assertEqual(entry['status'],'failed')
    self.assertEqual(entry['error_type'],'AssertionError')
    self.assertEqual(entry['capture_error'],'capture disk full')
    self.assertNotIn('failure_capture',entry)

  def test_dispatch_exception_is_preserved_without_reading_output(self):
    error = RuntimeError('original dispatch failure')
    def original(program,*args,**kwargs): raise error
    addresses = []
    string_at = ctypes.string_at
    def read(address,size):
      addresses.append(address)
      return string_at(address,size)
    with patch.object(XDNAProgram,'__call__',original),patch('extra.xdna.verify_llm.ctypes.string_at',side_effect=read):
      with self.assertRaises(RuntimeError) as raised,self.verifier.phase('dispatch'):
        self.program(*self.args)
      self.assertIs(raised.exception,error)
      self.assertIs(XDNAProgram.__call__,original)
    self.assertNotIn(self.c.ctypes.data,addresses)
    phase = json.loads(self.path.read_text())['phases'][0]
    self.assertEqual(phase['status'],'error')
    self.assertEqual(phase['gemms'][0]['status'],'error')

  def test_non_gemm_and_non_owner_thread_calls_are_passthrough(self):
    owner = threading.get_ident()
    other = XDNAProgram.__new__(XDNAProgram)
    other.meta = {'window':{}}
    def original(program,*args,**kwargs):
      if program is self.program: self.c[:] = self.expected if threading.get_ident()==owner else self.expected+100
      return 23
    with patch.object(XDNAProgram,'__call__',original):
      with self.verifier.phase('scope'):
        self.assertEqual(other('unused'),23)
        with ThreadPoolExecutor(max_workers=1) as pool:
          self.assertEqual(pool.submit(self.program,*self.args).result(),23)
        self.assertEqual(self.program(*self.args),23)
    phase = json.loads(self.path.read_text())['phases'][0]
    self.assertEqual(len(phase['gemms']),1)
    self.assertEqual(phase['gemms'][0]['status'],'passed')
    self.assertEqual(phase['program_calls'],{'window':1,'gemm':1})

  def test_reused_addresses_are_snapshotted_again_and_kernel_hash_is_retained(self):
    def original(program,*args,**kwargs): self.c[:] = self.a@self.b
    with patch.object(XDNAProgram,'__call__',original),self.verifier.phase('decode_replay',expected_gemms=2):
      self.program(*self.args)
      self.a[0,0] += 7
      self.program(*self.args)
    report = json.loads(self.path.read_text())
    first,second = report['phases'][0]['gemms']
    self.assertNotEqual(first['input_hashes']['a'],second['input_hashes']['a'])
    self.assertEqual(first['input_hashes']['b'],second['input_hashes']['b'])
    self.assertEqual(first['kernel_key'],second['kernel_key'])
    self.assertEqual(len(report['kernels']),1)
    kernel = report['kernels'][first['kernel_key']]
    self.assertEqual(kernel['payload_hashes']['pdi'],hashlib.sha256(self.program.pdi).hexdigest())
    self.assertEqual(kernel['payload_hashes']['instructions'],hashlib.sha256(self.program.instructions).hexdigest())

  def test_invalid_launch_and_nonfinite_inputs_never_dispatch(self):
    for kind in ('launch','nonfinite'):
      with self.subTest(kind=kind):
        if kind=='nonfinite': self.a[0,0] = np.nan
        original = Mock()
        kwargs = {'global_size':(2,1,1)} if kind=='launch' else {}
        with patch.object(XDNAProgram,'__call__',original):
          with self.assertRaises(ValueError),self.verifier.phase(kind): self.program(*self.args,**kwargs)
        original.assert_not_called()
        self.assertEqual(json.loads(self.path.read_text())['phases'][-1]['gemms'][0]['status'],'error')

  def test_expected_count_catches_unobserved_jit_work(self):
    with self.assertRaisesRegex(AssertionError,'expected 1 GEMMs'),self.verifier.phase('decode_replay',expected_gemms=1): pass
    report = json.loads(self.path.read_text())
    self.assertEqual(report['phases'][0]['status'],'error')
    self.assertEqual(report['phases'][0]['gemms'],[])

  def test_full_logit_failures_stay_failed_even_when_greedy_token_matches(self):
    expected = np.array([[1,2,3]],dtype=np.float32)
    with self.verifier.phase('prefill'): pass
    actual = expected.copy()
    actual[0,0] += .01
    result = self.verifier.record_logits(expected,actual)
    self.assertEqual(result['status'],'failed')
    self.assertTrue(result['token_match'])
    self.assertEqual(result['mismatches'],1)
    self.assertGreater(result['kl_cpu_to_actual'],0)
    self.assertEqual(json.loads(self.path.read_text())['phases'][0]['full_logits']['status'],'failed')
    # Tolerances alone do not permit a changed greedy token either.
    result = logit_comparison(np.array([[1,1.0001]],dtype=np.float32),np.array([[1.0001,1]],dtype=np.float32))
    self.assertEqual(result['mismatches'],0)
    self.assertEqual(result['status'],'failed')
    self.assertFalse(result['token_match'])
    with self.assertRaisesRegex(RuntimeError,'non-finite'):
      logit_comparison(expected,np.full_like(expected,np.nan))

if __name__ == '__main__': unittest.main()
