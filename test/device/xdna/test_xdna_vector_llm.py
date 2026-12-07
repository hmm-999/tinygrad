import contextlib, io, os, pathlib, sys, tempfile, unittest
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
        for meta in ({'gather':{}},{'window':{}},{}):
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

if __name__ == '__main__': unittest.main()
