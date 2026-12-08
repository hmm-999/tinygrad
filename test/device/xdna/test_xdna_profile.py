import contextlib, io, json, pathlib, tempfile, threading, unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from examples.xdna_profile import XDNAProfile
from tinygrad.renderer.xdna_gemm import gemm_layout
from tinygrad.runtime import ops_xdna
from tinygrad.runtime.ops_xdna import XDNAProgram
from tinygrad.runtime.support.xdna import XDNA

class TestXDNAProfile(unittest.TestCase):
  def setUp(self):
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.path = pathlib.Path(directory.name)/'profile.json'
    self.now = 0.0
    clock = patch('examples.xdna_profile.time.perf_counter',side_effect=lambda:self.now)
    clock.start()
    self.addCleanup(clock.stop)
    self.raw = XDNA.__new__(XDNA)

  def program(self,category):
    program = XDNAProgram.__new__(XDNAProgram)
    program.meta = {} if category == 'generic' else {category:{}}
    return program

  def test_categories_nested_timings_and_unmodified_calls(self):
    sentinel = object()
    observed = []
    def load(raw,*args,**kwargs):
      self.assertIs(raw,self.raw)
      observed.append(('load',args,kwargs))
      self.now += 2
      return sentinel
    def run(raw,*args,**kwargs):
      self.assertIs(raw,self.raw)
      observed.append(('run',args,kwargs))
      self.now += 3
      return sentinel
    def call(program,*args,**kwargs):
      observed.append(('program',args,kwargs))
      self.assertIs(self.raw.load(b'pdi',b'inst',columns=2),sentinel)
      self.now += 1
      self.assertIs(self.raw.run([sentinel],timeout_ms=123),sentinel)
      self.now += 4
      return sentinel
    categories = ('gemm','matvec','q4k_gemv','q8_gemv','gated_delta','pointwise','gather','window','generic')
    with patch.object(XDNAProgram,'__call__',call), patch.object(XDNA,'load',load), patch.object(XDNA,'run',run):
      profile = XDNAProfile(self.path,{'context_cache':2})
      with contextlib.redirect_stdout(io.StringIO()), profile.phase('prefill',input_tokens=17):
        self.now += 3
        for category in categories:
          self.assertIs(self.program(category)(sentinel,wait=True),sentinel)
        self.now += 2
      self.assertIs(XDNAProgram.__call__,call)
      self.assertIs(XDNA.load,load)
      self.assertIs(XDNA.run,run)
    report = json.loads(self.path.read_text())
    phase = report['phases'][0]
    self.assertEqual(report['metadata'],{'context_cache':2})
    self.assertEqual((phase['wall_s'],phase['program_wall_s'],phase['other_inference_s']),(10*len(categories)+5,10*len(categories),5))
    self.assertEqual(phase['input_tokens'],17)
    self.assertEqual(phase['validation'],{'status':'not_checked'})
    self.assertEqual(phase['gemm_input_dtypes'],{'float32':1})
    for category in phase['categories'].values():
      self.assertEqual(category,{'calls':1,'failures':0,'wall_s':10,'raw_load_calls':1,'raw_load_s':2,
                                 'raw_run_calls':1,'raw_run_s':3,'other_program_s':5})
    self.assertEqual(observed,[('program',(sentinel,),{'wait':True}),('load',(b'pdi',b'inst'),{'columns':2}),
                               ('run',([sentinel],),{'timeout_ms':123})]*len(categories))

  def test_failed_program_is_recorded_and_hooks_are_restored(self):
    error = RuntimeError('driver failed')
    def run(raw,*args,**kwargs):
      self.now += 2
      raise error
    def call(program):
      self.now += 1
      self.raw.run([])
    load = XDNA.load
    with patch.object(XDNAProgram,'__call__',call), patch.object(XDNA,'run',run):
      profile = XDNAProfile(self.path,{})
      with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError) as caught:
        with profile.phase('decode_replay'): self.program('gemm')()
      self.assertIs(caught.exception,error)
      self.assertIs(XDNAProgram.__call__,call)
      self.assertIs(XDNA.load,load)
      self.assertIs(XDNA.run,run)
      self.assertFalse(profile.active)
      # A later phase is independent and replaces the JSON with the complete history.
      with contextlib.redirect_stdout(io.StringIO()), profile.phase('empty'): self.now += 4
    phases = json.loads(self.path.read_text())['phases']
    self.assertEqual([phase['status'] for phase in phases],['error','ok'])
    self.assertEqual(phases[0]['error'],'RuntimeError')
    self.assertEqual(phases[0]['categories']['gemm']['failures'],1)
    self.assertEqual(phases[0]['categories']['gemm']['raw_run_calls'],1)
    self.assertEqual(phases[0]['categories']['gemm']['raw_run_s'],2)
    self.assertEqual(phases[0]['gemm_input_dtypes'],{'float32':1})
    self.assertNotIn('gemm_input_dtypes',phases[1])
    self.assertEqual(phases[1]['other_inference_s'],4)

  def test_gemm_input_dtypes_count_owner_calls_and_failures_per_phase(self):
    fp32,bf16 = self.program('gemm'),self.program('gemm')
    bf16.meta['gemm'].update(input_dtype='bfloat16',compute_tiles=2)
    observed = []
    error = RuntimeError('BF16 dispatch failed')
    def call(program,fail=False):
      observed.append((program,threading.get_ident()))
      if fail: raise error
    metadata = {'requested_dtype':'user-selected','details':{'input_dtype':'unchanged'}}
    profile = XDNAProfile(self.path,metadata)
    with patch.object(XDNAProgram,'__call__',call), contextlib.redirect_stdout(io.StringIO()):
      with profile.phase('prefill'):
        fp32()
        bf16()
        bf16()
        other = threading.Thread(target=bf16)
        other.start()
        other.join()
        with self.assertRaises(RuntimeError): bf16(fail=True)
        self.program('window')()
      with profile.phase('decode'): bf16()
    report = json.loads(self.path.read_text())
    self.assertEqual(report['metadata'],metadata)
    self.assertIs(profile.report['metadata'],metadata)
    prefill,decode = report['phases']
    self.assertEqual(prefill['gemm_input_dtypes'],{'float32':1,'bfloat16':3})
    self.assertEqual(prefill['gemm_compute_tiles'],{'1':1,'2':3})
    self.assertEqual(prefill['categories']['gemm']['calls'],4)
    self.assertEqual(prefill['categories']['gemm']['failures'],1)
    self.assertEqual(decode['gemm_input_dtypes'],{'bfloat16':1})
    self.assertEqual(decode['gemm_compute_tiles'],{'2':1})
    self.assertEqual(decode['categories']['gemm']['calls'],1)
    self.assertEqual(len(observed),7)
    self.assertEqual(sum(owner != threading.get_ident() for _,owner in observed),1)

  def test_profile_write_failure_does_not_replace_program_error(self):
    error = RuntimeError('original failure')
    original = XDNAProgram.__call__,XDNA.load,XDNA.run
    profile = XDNAProfile(self.path/'missing'/'profile.json',{})
    with self.assertRaises(RuntimeError) as caught:
      with profile.phase('prefill'): raise error
    self.assertIs(caught.exception,error)
    self.assertIn('Could not save XDNA profile',error.__notes__[0])
    self.assertEqual((XDNAProgram.__call__,XDNA.load,XDNA.run),original)
    self.assertFalse(profile.active)

  def test_bf16_source_packing_counts_completed_operands(self):
    shape = (3,64,576)
    aoff,boff,size = gemm_layout(shape,2,192)[3:]
    bf16,fp32 = self.program('gemm'),self.program('gemm')
    bf16.meta['gemm'].update(input_dtype='bfloat16',shape=shape,tile_k=192)
    token = object()
    def rectangle(packet,offset,address,rows,cols,row_stride,col_stride,pitch,itemsize):
      self.now += 1
      return token
    def panel(address,k,cols,pitch):
      self.now += 4
      if address < 0: raise ValueError('failed panel')
      return token
    def pack():
      # Use the same source address and put two weight rectangles before the activation.
      for offset,rows,cols in ((3*size+boff,2,3),(size+boff,4,2),(2*size+aoff,1,5)):
        self.assertIs(ops_xdna.pack_rectangle(None,offset,19,rows,cols,1,7,32,itemsize=2),token)
      self.assertIs(ops_xdna.pack_bf16_panel(19,7,3,pitch=32),token)
    def call(program,fail=False):
      if fail: ops_xdna.pack_bf16_panel(-1,7,3,32)
      if program is bf16:
        fp32()
        with ThreadPoolExecutor(max_workers=1) as pool: pool.submit(pack).result()
      pack()
    profile = XDNAProfile(self.path,{},profile_packing=True)
    with patch.object(ops_xdna,'pack_rectangle',rectangle), patch.object(ops_xdna,'pack_bf16_panel',panel), \
         patch.object(XDNAProgram,'__call__',call), contextlib.redirect_stdout(io.StringIO()):
      with profile.phase('decode'):
        bf16()
        pack()  # outside an XDNA program
      with self.assertRaisesRegex(ValueError,'failed panel'), profile.phase('failed'): bf16(fail=True)
      self.assertIs(ops_xdna.pack_rectangle,rectangle)
      self.assertIs(ops_xdna.pack_bf16_panel,panel)
      ordinary = XDNAProfile(self.path,{})
      with ordinary.phase('ordinary'):
        self.assertIs(ops_xdna.pack_rectangle,rectangle)
        self.assertIs(ops_xdna.pack_bf16_panel,panel)
    passed,failed = profile.report['phases']
    self.assertEqual(passed['bf16_packing'],{
      'weight_rectangle':{'calls':2,'source_bytes':28,'wall_s':2.0},
      'activation_rectangle':{'calls':1,'source_bytes':10,'wall_s':1.0},
      'weight_panel':{'calls':1,'source_bytes':42,'wall_s':4.0}})
    self.assertEqual(failed['status'],'error')
    self.assertTrue(all(v == {'calls':0,'source_bytes':0,'wall_s':0.0} for v in failed['bf16_packing'].values()))
    self.assertNotIn('bf16_packing',ordinary.report['phases'][0])

  def test_packing_cli_requires_xdna_profile(self):
    from examples.xdna_llm import main
    for args in (['--profile-packing'],['--profile','--profile-packing','--device','CPU']):
      stderr = io.StringIO()
      with self.subTest(args=args), patch('sys.argv',['xdna_llm',*args]), contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
        main()
      self.assertEqual(caught.exception.code,2)
      self.assertIn('--profile-packing requires --profile and the XDNA device',stderr.getvalue())

  def test_validation_is_recorded_separately_without_changing_phase_timings(self):
    profile = XDNAProfile(self.path,{})
    with contextlib.redirect_stdout(io.StringIO()), profile.phase('prefill'): self.now += 3
    profile.record_validation('passed',rtol=2e-4,atol=2e-4,max_error=1e-5,token_match=True)
    phase = json.loads(self.path.read_text())['phases'][0]
    self.assertEqual(phase['validation'],{'status':'passed','rtol':2e-4,'atol':2e-4,'max_error':1e-5,'token_match':True})
    with contextlib.redirect_stdout(io.StringIO()), profile.phase('decode_eager'): self.now += 4
    error = AssertionError('CPU mismatch')
    profile.record_validation('failed',rtol=2e-4,atol=2e-4,max_error=1.0,token_match=False,error=error)
    phases = json.loads(self.path.read_text())['phases']
    self.assertEqual([phase['wall_s'] for phase in phases],[3,4])
    self.assertEqual([phase['status'] for phase in phases],['ok','ok'])
    self.assertEqual([phase['validation']['status'] for phase in phases],['passed','failed'])
    self.assertEqual(phases[1]['validation'],{'status':'failed','rtol':2e-4,'atol':2e-4,'max_error':1.0,
                                            'token_match':False,'error':'AssertionError'})

  def test_validation_write_failure_preserves_original_error(self):
    profile = XDNAProfile(self.path,{})
    with contextlib.redirect_stdout(io.StringIO()), profile.phase('prefill'): self.now += 3
    error = AssertionError('CPU mismatch')
    with patch.object(pathlib.Path,'write_text',side_effect=OSError('write failed')):
      with self.assertRaises(AssertionError) as caught:
        try: raise error
        except AssertionError as exc:
          profile.record_validation('failed',max_error=1.0,token_match=False,error=exc)
          raise
    self.assertIs(caught.exception,error)
    self.assertIn('Could not save XDNA validation',error.__notes__[0])
    self.assertEqual(profile.report['phases'][-1]['validation']['status'],'failed')

if __name__ == '__main__': unittest.main()
