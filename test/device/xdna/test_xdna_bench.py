import contextlib, io, json, pathlib, tempfile, unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from examples import xdna_bench as bench
from tinygrad.device import Device
from tinygrad.helpers import Context, DEV, Target

class AMDLLVMRenderer: pass

class FakeDevice:
  def __init__(self,backend): self.backend = backend
  def canonicalize(self,device):
    if device != 'AMD': raise AssertionError(f'tensor device must be canonical, got {device}')
    return device
  def __getitem__(self,device): return self.backend
  def target_for(self,device): return Target(device='AMD',renderer='LLVM',arch='gfx1152',interface='KFD')
  def renderer_for(self,device): return AMDLLVMRenderer()

class TestXDNABench(unittest.TestCase):
  def test_independent_bf16_rounding_and_raw_storage(self):
    bits = np.array([0,0x80000000,0x3f808000,0x3f818000,0xbf808000,0xbf818000,0x00008000,0x00018000,
                     0x7f800000,0xff800000,0x7f800001,0xffc12345],np.uint32)
    expected = np.array([0,0x8000,0x3f80,0x3f82,0xbf80,0xbf82,0,2,0x7f80,0xff80,0x7fc0,0xffc1],np.uint16)
    words,reference = bench.prepare_input(bits.view(np.float32),'bfloat16')
    np.testing.assert_array_equal(words,expected)
    np.testing.assert_array_equal(reference.view(np.uint32),expected.astype(np.uint32)<<16)
    self.assertEqual(words.dtype,np.uint16)
    original = np.arange(12,dtype=np.float32).reshape(3,4)
    stored,reference = bench.prepare_input(original,'float32')
    np.testing.assert_array_equal(stored,original)
    np.testing.assert_array_equal(reference,original)

  def test_small_cpu_jit_both_input_dtypes_and_transposes(self):
    with Context(DEV='CPU:CLANG'):
      backend = Device['CPU']
      for dtype in ('float32','bfloat16'):
        for transpose in (False,True):
          with self.subTest(dtype=dtype,transpose=transpose):
            case = {'shape_mkn':[3,5,7],'transpose_b':transpose,'samples_s':[],'status':'running'}
            bench.run_case(case,np.random.default_rng(42),backend,'CPU',dtype,3,2,3e-4,2e-4)
            self.assertEqual(case['status'],'passed')
            self.assertTrue(case['changed_input_pass'])
            self.assertEqual(len(case['samples_s']),2)
            width = 2 if dtype == 'bfloat16' else 4
            self.assertEqual(case['input_bytes'],{'a':3*5*width,'b':5*7*width})

  def args(self,path):
    return SimpleNamespace(device='KFD+AMD:LLVM',input_dtype='bfloat16',warmup=3,repeats=2,seed=42,output=path)

  def test_full_target_context_metadata_and_recoverable_case_failure(self):
    backend = SimpleNamespace(synchronize=Mock())
    seen = []
    previous = repr(DEV)
    def run(case,rng,actual,device,dtype,*args):
      self.assertIs(actual,backend)
      self.assertEqual((repr(DEV),device,dtype),('KFD+AMD:LLVM','AMD','bfloat16'))
      seen.append(case['shape_mkn'])
      if len(seen) == 1:
        case['stage'] = 'warmup'
        raise RuntimeError('compiler baseline failure')
      case.update(status='passed',changed_input_pass=True)
    with tempfile.TemporaryDirectory() as tmp, patch.object(bench,'Device',FakeDevice(backend)), \
         patch.object(bench,'SHAPES',((1,2,3,False),(2,3,4,True))), patch.object(bench,'run_case',run), contextlib.redirect_stdout(io.StringIO()):
      path = pathlib.Path(tmp)/'report.json'
      report = bench.benchmark(self.args(path))
      self.assertEqual(json.loads(path.read_text()),report)
    self.assertEqual(repr(DEV),previous)
    self.assertEqual(report['status'],'failed')
    self.assertEqual([case['status'] for case in report['cases']],['failed','passed'])
    self.assertEqual(report['cases'][0]['error'],{'type':'RuntimeError','message':'compiler baseline failure'})
    self.assertEqual(report['cases'][0]['stage'],'warmup')
    self.assertEqual((report['target'],report['resolved_target']),('KFD+AMD:LLVM','KFD+AMD:LLVM:gfx1152'))
    self.assertEqual((report['device'],report['arch'],report['interface'],report['renderer']),('AMD','gfx1152','KFD','LLVM'))
    self.assertNotIn('context_cache',report)
    self.assertNotIn('peano',report)
    self.assertEqual(len(seen),2)
    backend.synchronize.assert_called_once()

  def test_failed_synchronization_stops_remaining_cases(self):
    backend = SimpleNamespace(synchronize=Mock(side_effect=RuntimeError('device unavailable')))
    with tempfile.TemporaryDirectory() as tmp, patch.object(bench,'Device',FakeDevice(backend)), \
         patch.object(bench,'SHAPES',((1,2,3,False),(2,3,4,True))), \
         patch.object(bench,'run_case',side_effect=RuntimeError('execution failed')) as run, contextlib.redirect_stdout(io.StringIO()):
      report = bench.benchmark(self.args(pathlib.Path(tmp)/'report.json'))
    self.assertEqual(report['status'],'failed')
    self.assertEqual([case['status'] for case in report['cases']],['failed','skipped'])
    self.assertEqual(report['cases'][0]['synchronize_error']['message'],'device unavailable')
    run.assert_called_once()

  def test_initialization_failure_is_saved_without_running_cases(self):
    class Unavailable(FakeDevice):
      def __getitem__(self,device): raise RuntimeError('requested interface unavailable')
    with tempfile.TemporaryDirectory() as tmp, patch.object(bench,'Device',Unavailable(None)), \
         patch.object(bench,'SHAPES',((1,2,3,False),(2,3,4,True))),patch.object(bench,'run_case') as run, \
         contextlib.redirect_stdout(io.StringIO()):
      path = pathlib.Path(tmp)/'report.json'
      report = bench.benchmark(self.args(path))
      self.assertEqual(json.loads(path.read_text()),report)
    self.assertEqual(report['status'],'failed')
    self.assertEqual(report['device_error']['message'],'requested interface unavailable')
    self.assertEqual((report['interface'],report['renderer'],report['arch']),('KFD','LLVM',None))
    self.assertEqual([case['status'] for case in report['cases']],['skipped','skipped'])
    run.assert_not_called()

  def test_main_defaults_and_nonzero_failure_status(self):
    for status,exitcode in (('ok',0),('failed',1)):
      with patch('sys.argv',['xdna_bench.py']),patch.object(bench,'benchmark',return_value={'status':status}) as run:
        self.assertEqual(bench.main(),exitcode)
      args = run.call_args.args[0]
      self.assertEqual((args.device,args.input_dtype,args.warmup,args.repeats),('XDNA','float32',3,5))

if __name__ == '__main__': unittest.main()
