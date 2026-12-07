import contextlib, io, json, pathlib, tempfile, unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from extra.xdna import verify_llm
from tinygrad.helpers import DEV

class FakeTensor:
  """NumPy storage only: the diagnostic loop must never initialize a device in these tests."""
  def __init__(self,values,device): self.values,self.device = np.asarray(values),device
  @classmethod
  def empty(cls,*shape,device): return cls(np.empty(shape,dtype=np.float32),device)
  def realize(self): return self
  def float(self): return self
  def numpy(self): return self.values.copy()

class FakeBlock:
  def __init__(self): self.initializations = []
  def _init_state(self,dummy):
    self.initializations.append((dummy.values.shape,dummy.device))
    self.cache_kv = FakeTensor(np.zeros(1,dtype=np.float32),dummy.device)

class FakeModel:
  def __init__(self,outputs,device,context):
    self.outputs,self.device,self.calls = outputs,device,[]
    self.config,self.blk = SimpleNamespace(max_context=context,dim=4),[FakeBlock()]
  def logits(self,x,pos):
    position = pos if isinstance(pos,int) else pos.arg.val
    self.calls.append((x.values.tolist(),position,repr(DEV)))
    output = self.outputs[len(self.calls)-1]
    if isinstance(output,BaseException): raise output
    return FakeTensor(np.asarray(output,dtype=np.float32),self.device)

class FakeTokenizer:
  def __init__(self,eos): self.eos = eos
  def encode(self,prompt): return [8,9,10]
  def decode(self,tokens): return ''.join(f'<{token}>' for token in tokens)
  def is_end(self,token): return token == self.eos

class TestXDNAVerifyLLMRun(unittest.TestCase):
  @contextlib.contextmanager
  def fake_run(self,cpu_outputs,actual_outputs,*,eos=None,model_context=64,phase_error=None):
    with tempfile.TemporaryDirectory() as directory,contextlib.ExitStack() as stack:
      path = pathlib.Path(directory)/'report.json'
      cpu,actual = FakeModel(cpu_outputs,'CPU',model_context),FakeModel(actual_outputs,'XDNA',model_context)
      jit_calls,expected_counts = [],[]
      def fake_jit(function):
        def call(x,pos):
          jit_calls.append(pos.arg.val)
          return function(x,pos)
        return call
      original_phase = verify_llm.GemmVerifier.phase
      @contextlib.contextmanager
      def model_phase(verifier,name,*,expected_gemms=None,**metadata):
        # This fixture isolates the main loop. The separate verifier tests check
        # real program invocation counts and snapshots; no kernels execute here.
        expected_counts.append(expected_gemms)
        with original_phase(verifier,name,**metadata):
          yield
          if phase_error is not None: raise phase_error
      stack.enter_context(patch.object(verify_llm,'Tensor',FakeTensor))
      stack.enter_context(patch.object(verify_llm,'TinyJit',fake_jit))
      loader = stack.enter_context(patch.object(verify_llm,'load_models',return_value=(cpu,actual)))
      download = stack.enter_context(patch.object(verify_llm,'checkpoint',side_effect=AssertionError('unexpected model download')))
      stack.enter_context(patch.object(verify_llm.SimpleTokenizer,'from_hf',return_value=FakeTokenizer(eos)))
      stack.enter_context(patch.object(verify_llm.GemmVerifier,'phase',model_phase))
      stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
      def run(tokens):
        return verify_llm.main(['--run','--model',str(path.parent/'model'),'--prompt','prompt','--tokens',str(tokens),
                                '--max-context','64','--report',str(path)])
      yield SimpleNamespace(run=run,path=path,cpu=cpu,actual=actual,jit_calls=jit_calls,loader=loader,download=download,
                            expected_counts=expected_counts)

  def test_opt_in_gate_precedes_download_model_loading_and_verifier_creation(self):
    with patch.object(verify_llm,'checkpoint') as download,patch.object(verify_llm,'load_models') as load, \
         patch.object(verify_llm,'GemmVerifier') as verifier,contextlib.redirect_stderr(io.StringIO()):
      with self.assertRaises(SystemExit) as raised: verify_llm.main([])
    self.assertEqual(raised.exception.code,2)
    download.assert_not_called()
    load.assert_not_called()
    verifier.assert_not_called()

  def test_logit_metrics_retain_strict_failure_and_token_mismatch(self):
    expected = np.array([0,2,1],dtype=np.float32)
    for delta,status,mismatches in ((0.0003,'passed',0),(0.0005,'failed',1)):
      actual = expected.copy()
      actual[2] += delta
      result = verify_llm.logit_comparison(expected,actual)
      self.assertEqual((result['status'],result['mismatches']),(status,mismatches))
      self.assertEqual((result['rtol'],result['atol']),(2e-4,2e-4))
      self.assertTrue(result['token_match'])
    expected = np.array([0,1,0.9999],dtype=np.float32)
    actual = np.array([0,0.9999,1],dtype=np.float32)
    result = verify_llm.logit_comparison(expected,actual)
    self.assertEqual((result['status'],result['mismatches'],result['token_match']),('failed',0,False))
    self.assertEqual((result['cpu_token'],result['actual_token']),(1,2))

  def test_kl_is_stable_descriptive_and_does_not_override_strict_logits(self):
    expected = np.array([0,1,2],dtype=np.float32)
    shifted = verify_llm.logit_comparison(expected,expected+3)
    self.assertEqual(shifted['status'],'failed')
    self.assertEqual(shifted['mismatches'],3)
    self.assertTrue(shifted['token_match'])
    self.assertAlmostEqual(shifted['kl_cpu_to_actual'],0,places=14)
    # A saturated softmax would overflow if exponentiated before subtracting max.
    expected = np.array([10000,9999,-10000],dtype=np.float32)
    actual = np.array([10000,9998,-10000],dtype=np.float32)
    result = verify_llm.logit_comparison(expected,actual)
    probabilities = np.array([1,np.exp(-1)],dtype=np.float64)
    probabilities /= probabilities.sum()
    reference = probabilities[0]*np.log((1+np.exp(-2))/(1+np.exp(-1)))
    reference += probabilities[1]*np.log(np.exp(1)*(1+np.exp(-2))/(1+np.exp(-1)))
    self.assertTrue(np.isfinite(result['kl_cpu_to_actual']))
    self.assertAlmostEqual(result['kl_cpu_to_actual'],reference,places=12)
    # Absolute logit size allows this difference under the unchanged rtol; KL
    # remains a diagnostic and must not introduce an additional rejection rule.
    self.assertEqual(result['status'],'passed')
    self.assertGreater(result['kl_cpu_to_actual'],0.05)

  def test_failures_continue_with_actual_prefix_and_remain_failed_after_passing_replays(self):
    cpu = [[0,0,2,1],[0,0,2,1.9999],[0,3,1,0],[4,1,0,0],[0,0,2,0]]
    actual = [[0,0,2.05,1],[0,0,1.9999,2],*cpu[2:]]
    with self.fake_run(cpu,actual) as trace:
      self.assertEqual(trace.run(5),2)
      report = json.loads(trace.path.read_text())
      self.assertEqual(report['status'],'full_logits_failed')
      self.assertEqual((report['gemm_validation'],report['full_model_validation']),('passed','failed'))
      self.assertEqual([phase['full_logits']['status'] for phase in report['phases']],['failed','failed','passed','passed','passed'])
      self.assertEqual(report['phases'][1]['full_logits']['mismatches'],0)
      self.assertFalse(report['phases'][1]['full_logits']['token_match'])
      self.assertEqual(report['completion'],'prompt<2><3><1><0><2>')
      self.assertEqual(report['decode_replays'],2)
      expected = [([[8,9,10]],0),([[2]],3),([[3]],4),([[1]],5),([[0]],6)]
      self.assertEqual([(x,pos) for x,pos,_ in trace.cpu.calls],expected)
      self.assertEqual([(x,pos) for x,pos,_ in trace.actual.calls],expected)
      self.assertTrue(all(device=='CPU' for _,_,device in trace.cpu.calls))
      self.assertTrue(all(device=='XDNA' for _,_,device in trace.actual.calls))
      self.assertEqual(trace.jit_calls,[3,4,5,6])
      self.assertEqual(trace.expected_counts,[8]*5)
      self.assertEqual([phase['name'] for phase in report['phases']],
                       ['prefill','decode_eager','decode_capture','decode_replay','decode_replay'])
      for model,device in ((trace.cpu,'CPU'),(trace.actual,'XDNA')):
        self.assertEqual(model.blk[0].initializations,[((1,3,4),device)])
      trace.download.assert_not_called()

  def test_eos_reports_observed_replays_and_omits_end_token_from_completion(self):
    for end_step in (0,2,3):
      with self.subTest(end_step=end_step):
        outputs = [[0,2,1,0]]*end_step+[[0,0,0,3]]
        with self.fake_run(outputs,outputs,eos=3) as trace:
          self.assertEqual(trace.run(8),0)
          report = json.loads(trace.path.read_text())
          self.assertEqual(report['status'],'passed')
          self.assertEqual(len(report['phases']),end_step+1)
          self.assertEqual(report['decode_replays'],int(end_step==3))
          self.assertEqual(report['completion'],'prompt'+'<1>'*end_step)
          self.assertEqual(len(trace.cpu.calls),end_step+1)
          self.assertEqual(len(trace.actual.calls),end_step+1)
          self.assertEqual(len(trace.jit_calls),end_step)

  def test_execution_and_kernel_check_errors_abort_and_preserve_original_error(self):
    outputs = [[0,2,1],[0,1,2],[2,1,0]]
    for kind in ('cpu','actual','kernel'):
      with self.subTest(kind=kind):
        error = AssertionError('compiled kernel check failed') if kind=='kernel' else RuntimeError('execution failed')
        cpu = [error,*outputs[1:]] if kind=='cpu' else outputs
        actual = [error,*outputs[1:]] if kind=='actual' else outputs
        with self.fake_run(cpu,actual,phase_error=error if kind=='kernel' else None) as trace:
          with self.assertRaises(type(error)) as caught: trace.run(3)
          self.assertIs(caught.exception,error)
          report = json.loads(trace.path.read_text())
          self.assertEqual((report['status'],report['error_type']),('error',type(error).__name__))
          self.assertEqual(len(trace.cpu.calls),1)
          self.assertEqual(len(trace.actual.calls),0 if kind=='cpu' else 1)
          self.assertEqual(trace.jit_calls,[])
          self.assertTrue(all(phase['full_logits']['status']=='not_checked' for phase in report['phases']))
          self.assertNotIn('completion',report)

  def test_nonfinite_logits_abort_instead_of_continuing_as_precision_failures(self):
    finite = [0,2,1]
    for kind in ('cpu','actual'):
      for value in (float('nan'),float('inf'),float('-inf')):
        with self.subTest(kind=kind,value=value):
          invalid = [0,value,1]
          cpu,actual = ([invalid,finite],[finite,finite]) if kind=='cpu' else ([finite,finite],[invalid,finite])
          with self.fake_run(cpu,actual) as trace:
            with self.assertRaisesRegex(RuntimeError,'non-finite'): trace.run(2)
            report = json.loads(trace.path.read_text())
            self.assertEqual(report['status'],'error')
            self.assertEqual((len(trace.cpu.calls),len(trace.actual.calls)),(1,1))
            self.assertEqual(trace.jit_calls,[])
            self.assertNotIn('completion',report)

  def test_checkpoint_context_limit_is_rechecked_before_initialization_or_execution(self):
    with self.fake_run([],[],model_context=3) as trace:
      with self.assertRaisesRegex(ValueError,'context capacity'): trace.run(2)
      report = json.loads(trace.path.read_text())
      self.assertEqual(report['status'],'error')
      self.assertEqual((trace.cpu.calls,trace.actual.calls),([],[]))
      self.assertEqual((trace.cpu.blk[0].initializations,trace.actual.blk[0].initializations),([],[]))

if __name__ == '__main__': unittest.main()
