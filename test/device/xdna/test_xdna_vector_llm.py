import contextlib, hashlib, io, json, os, pathlib, sys, tempfile, unittest
from unittest.mock import patch
from extra.xdna import vector_llm
from tinygrad.runtime.ops_xdna import XDNAProgram

class TestXDNAVectorLLM(unittest.TestCase):
  def setUp(self):
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.directory = pathlib.Path(directory.name)
    (self.directory/'kernel.pdi').write_bytes(b'vector-pdi')
    (self.directory/'insts.bin').write_bytes(b'\x01\x00\x00\x00')

  def test_only_gemm_payloads_change_after_original_constructor(self):
    events,marker = [],object()
    def original(program,meta,*,signature):
      events.append('validated')
      program.meta,program.signature = meta,signature
      program.pdi,program.instructions = b'original-pdi',b'original-instructions'
    def build(meta,mode,artifacts,peano,aiecc):
      self.assertEqual(events[-1],'validated')
      self.assertEqual((mode,artifacts,peano,aiecc),('vector',self.directory,'peano','aiecc'))
      self.assertIn('gemm',meta)
      events.append('built')
      return {'directory':str(self.directory)}
    with patch.object(XDNAProgram,'__init__',original), patch.object(vector_llm,'build',side_effect=build) as builder, \
         patch.dict(os.environ,{'XDNA_GEMM_MODE':'previous-mode'}):
      with vector_llm.vector_gemm(self.directory,'peano','aiecc'):
        self.assertEqual(os.environ['XDNA_GEMM_MODE'],'experimental-safe-vector')
        gemm = XDNAProgram({'gemm':{}},signature=marker)
        self.assertEqual((gemm.pdi,gemm.instructions),(b'vector-pdi',b'\x01\x00\x00\x00'))
        self.assertIs(gemm.signature,marker)
        for meta in ({'gather':{}},{'window':{}},{'gemm':{'input_dtype':'bfloat16'}},{}):
          program = XDNAProgram(meta,signature=marker)
          self.assertEqual((program.pdi,program.instructions),(b'original-pdi',b'original-instructions'))
          self.assertIs(program.signature,marker)
        builder.assert_called_once()
      self.assertIs(XDNAProgram.__init__,original)
      self.assertEqual(os.environ['XDNA_GEMM_MODE'],'previous-mode')

  def test_original_validation_failure_does_not_build_and_restores_hooks(self):
    error = ValueError('metadata rejected')
    def original(program,*args,**kwargs): raise error
    with patch.object(XDNAProgram,'__init__',original), patch.object(vector_llm,'build') as builder, patch.dict(os.environ):
      os.environ.pop('XDNA_GEMM_MODE',None)
      with self.assertRaises(ValueError) as caught:
        with vector_llm.vector_gemm(self.directory,'peano','aiecc'): XDNAProgram(None)
      self.assertIs(caught.exception,error)
      self.assertIs(XDNAProgram.__init__,original)
      self.assertNotIn('XDNA_GEMM_MODE',os.environ)
      builder.assert_not_called()

  def test_build_failure_restores_constructor_and_environment(self):
    error = RuntimeError('compiler failed')
    def original(program,*args,**kwargs): program.meta = {'gemm':{}}
    with patch.object(XDNAProgram,'__init__',original), patch.object(vector_llm,'build',side_effect=error), \
         patch.dict(os.environ,{'XDNA_GEMM_MODE':'scalar'}):
      with self.assertRaises(RuntimeError) as caught:
        with vector_llm.vector_gemm(self.directory,'peano','aiecc'): XDNAProgram(None)
      self.assertIs(caught.exception,error)
      self.assertIs(XDNAProgram.__init__,original)
      self.assertEqual(os.environ['XDNA_GEMM_MODE'],'scalar')

  def test_missing_run_gate_never_calls_model_or_builder(self):
    with patch('examples.xdna_llm.main') as model, patch.object(vector_llm,'build') as builder, \
         contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
      vector_llm.main(['--tokens','4'])
    self.assertEqual(caught.exception.code,2)
    model.assert_not_called()
    builder.assert_not_called()

  def test_main_forwards_arguments_and_restores_state_on_model_failure(self):
    original_constructor,original_argv = XDNAProgram.__init__,sys.argv
    forwarded = ['--model','local-model','--tokens','4','--verify','--profile','profile.json']
    error = RuntimeError('model failed')
    def model():
      self.assertEqual(sys.argv,['examples.xdna_llm',*forwarded])
      self.assertIsNot(XDNAProgram.__init__,original_constructor)
      self.assertEqual(os.environ['XDNA_GEMM_MODE'],'experimental-safe-vector')
      raise error
    with patch('examples.xdna_llm.main',side_effect=model), contextlib.redirect_stdout(io.StringIO()), \
         patch.dict(os.environ,{'XDNA_PEANO':'peano','XDNA_AIECC':'aiecc','XDNA_GEMM_MODE':'scalar'}):
      with self.assertRaises(RuntimeError) as caught:
        vector_llm.main(['--run','--artifacts',str(self.directory),'--',*forwarded])
      self.assertIs(caught.exception,error)
      self.assertEqual(os.environ['XDNA_GEMM_MODE'],'scalar')
    self.assertIs(XDNAProgram.__init__,original_constructor)
    self.assertIs(sys.argv,original_argv)

  def test_main_enables_cpu_verification_when_not_requested(self):
    def model(): self.assertEqual(sys.argv,['examples.xdna_llm','--tokens','4','--verify'])
    with patch('examples.xdna_llm.main',side_effect=model) as run, contextlib.redirect_stdout(io.StringIO()), \
         patch.dict(os.environ,{'XDNA_PEANO':'peano','XDNA_AIECC':'aiecc'}):
      vector_llm.main(['--run','--tokens','4'])
    run.assert_called_once()

  def test_manifest_records_loaded_bytes_before_execution_and_deduplicates(self):
    path = self.directory/'run.json'
    source = b'generated kernel source'
    (self.directory/'kernel.cpp').write_bytes(source)
    artifact = {'directory':str(self.directory),'fingerprint':'build-fingerprint','commands':[['peano/bin/clang++'],['aiecc']],
                'artifact_hashes':{'kernel.pdi':'deliberately wrong cached hash','insts.bin':'not trusted'}}
    def original(program,*args): program.meta = {'gemm':{}}
    with patch.object(XDNAProgram,'__init__',original), patch.object(vector_llm,'build',return_value=artifact):
      with vector_llm.RunManifest(path,['examples.xdna_llm','--verify'],'peano','aiecc') as tracker:
        with vector_llm.vector_gemm(self.directory,'peano','aiecc',tracker):
          first,second = XDNAProgram(None),XDNAProgram(None)
          report = json.loads(path.read_text())
          self.assertEqual(report['status'],'running')
          self.assertEqual(len(report['artifacts']),1)
          entry = report['artifacts'][0]
          self.assertEqual(entry['payload_sha256'],{'kernel.pdi':hashlib.sha256(first.pdi).hexdigest(),
                                                   'insts.bin':hashlib.sha256(first.instructions).hexdigest()})
          self.assertEqual((first.pdi,first.instructions),(second.pdi,second.instructions))
          self.assertEqual(entry['source_sha256'],hashlib.sha256(source).hexdigest())
          self.assertEqual(entry['build_fingerprint'],artifact['fingerprint'])
          self.assertEqual(entry['commands'],artifact['commands'])
      report = json.loads(path.read_text())
      self.assertEqual(report['status'],'completed')
      self.assertEqual(report['toolchain'],{'peano':'peano','aiecc':'aiecc'})

  def test_main_manifest_survives_model_validation_failure(self):
    path = self.directory/'failed.json'
    (self.directory/'kernel.cpp').write_text('generated source')
    artifact = {'directory':str(self.directory),'fingerprint':'fingerprint','commands':[]}
    error = AssertionError('logits exceed tolerance')
    def original(program,*args): program.meta = {'gemm':{}}
    def model():
      XDNAProgram(None)
      self.assertEqual(json.loads(path.read_text())['status'],'running')
      raise error
    with patch.object(XDNAProgram,'__init__',original), patch.object(vector_llm,'build',return_value=artifact), \
         patch('examples.xdna_llm.main',side_effect=model), contextlib.redirect_stdout(io.StringIO()), \
         patch.dict(os.environ,{'XDNA_PEANO':'peano','XDNA_AIECC':'aiecc'}):
      with self.assertRaises(AssertionError) as caught:
        vector_llm.main(['--run','--manifest',str(path),'--tokens','4'])
      self.assertIs(caught.exception,error)
      self.assertIs(XDNAProgram.__init__,original)
    report = json.loads(path.read_text())
    self.assertEqual((report['status'],report['error_type']),('failed','AssertionError'))
    self.assertEqual(report['model_argv'],['examples.xdna_llm','--tokens','4','--verify'])
    self.assertEqual(len(report['artifacts']),1)

if __name__ == '__main__': unittest.main()
