import ctypes, json, pathlib, struct, tempfile, threading, unittest
from unittest.mock import patch
import numpy as np
from extra.xdna import bf16_bench as bench

class TestXDNABF16Bench(unittest.TestCase):
  def test_comparison_preserves_finite_bits_zero_and_infinity_signs(self):
    reference = np.array([0,0x80000000,0x7f800000,0xff800000,0x7fc10000,0x3f800000],np.uint32).view(np.float32)
    actual = np.array([0x80000000,0,0xff800000,0x7f800000,0x7fc20000,0x3f800001],np.uint32).view(np.float32)
    error = bench.errors(reference,actual)
    self.assertEqual(error['bit_mismatches'],6)
    self.assertEqual(error['semantic_mismatches'],5)
    self.assertEqual(error['nonfinite_class_mismatches'],2)

  def test_inputs_detect_unwritten_outputs_mutation_and_preserve_addresses(self):
    data = bench.Inputs('fallback')
    data.reset()
    with self.assertRaisesRegex(AssertionError,'unwritten'): data.check()
    data.output[:] = data.reference
    data.check()
    data.a[0,0] ^= 1
    with self.assertRaisesRegex(AssertionError,'storage changed'): data.check()
    addresses,hashes = data.args,data.input_hashes
    data.change()
    self.assertEqual(data.args,addresses)
    self.assertNotEqual(data.input_hashes,hashes)

  def test_paired_harness_and_transposed_bf16_storage_on_fake_device(self):
    class Raw:
      def __init__(self,**kwargs): self.lock = threading.RLock()
      def __enter__(self): return self
      def __exit__(self,*args): pass
      def alloc(self,size): return object()
      def load(self,*args): pass
      def run(self,*args): pass
    def gemm(program,args,wait,timeout):
      m,n,k = program.meta['gemm']['shape']
      a = np.ctypeslib.as_array((ctypes.c_uint16*(m*k)).from_address(args[0])).reshape(m,k)
      b = np.ctypeslib.as_array((ctypes.c_uint16*(k*n)).from_address(args[1])).reshape(n,k)
      output = np.ctypeslib.as_array((ctypes.c_float*(m*n)).from_address(args[2])).reshape(m,n)
      with np.errstate(over='ignore',invalid='ignore',under='ignore'): output[:] = bench.widen(a)@bench.widen(b).T
      program.dev.raw.run()
      return 0.01
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      artifacts = {}
      for case in ('tail','fallback'):
        artifacts[case] = {}
        meta = json.dumps(bench.metadata(*bench.CASES[case])).encode()
        for mode in bench.MODES:
          directory = root/f'{case}-{mode}'
          directory.mkdir()
          pdi,inst = mode.encode(),bytes(4)
          (directory/'kernel.xdna').write_bytes(b'XDNA\x01'+struct.pack('<III',len(meta),len(pdi),len(inst))+meta+pdi+inst)
          artifacts[case][mode] = {'directory':str(directory)}
      with patch('tinygrad.runtime.support.xdna.XDNA',Raw),patch('tinygrad.runtime.ops_xdna.XDNAProgram._gemm',gemm),patch('builtins.print'):
        results = bench.benchmark(list(artifacts),artifacts,root,warmups=1,repeats=2)
      self.assertEqual(json.loads((root/'results.json').read_text()),json.loads(json.dumps(results)))
      for result in results:
        self.assertNotEqual(result['input_hashes']['measured'],result['input_hashes']['fresh'])
        self.assertEqual(result['fresh_scalar_vs_native']['semantic_mismatches'],0)
        self.assertEqual(len(result['scalar_vs_native']),2)
        for mode in bench.MODES: self.assertEqual(len(result['samples'][mode]),2)

if __name__ == '__main__': unittest.main()
