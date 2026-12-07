import pathlib, tempfile, unittest
from unittest.mock import patch
from extra.xdna.fp32_probe import Comparison, build, cases, host_refs, semantic_equal

class TestXDNAFP32Probe(unittest.TestCase):
  def test_reference_rounds_product_before_addition(self):
    # (1+2^-23)*(1-2^-23) rounds to 1 before subtracting 1. FMA would differ.
    self.assertEqual(host_refs(0x3f800001,0x3f7ffffe,0xbf800000)[::2],(0x3f800000,0))
    self.assertEqual(host_refs(0x00800000,0x3f000000,0)[0],0x00400000)  # gradual underflow
    self.assertEqual(host_refs(0x7f7fffff,0x40000000,0)[0],0x7f800000)  # overflow
    self.assertEqual(host_refs(0x80000000,0x3f800000,0)[0],0x80000000)  # negative zero
    self.assertEqual(host_refs(0x3f800000,0xbf800001,0)[1],0xb4000000)  # adjacent cancellation

  def test_semantics_preserve_signed_zero_and_finite_differences(self):
    self.assertTrue(semantic_equal(0x7fc00001,0xffc12345))
    for a,b in ((0,0x80000000),(0x7f800000,0xff800000),(0x7fc00000,0x7f800000),(0x3f803619,0x3f803618)):
      self.assertFalse(semantic_equal(a,b))
    comparison = Comparison()
    comparison.add('nan',(),0x7fc00001,0xffc12345)
    comparison.add('zero',(),0,0x80000000)
    comparison.add('underflow',(),1,0)
    self.assertEqual((comparison.bit_mismatches,comparison.semantic_mismatches),(3,2))
    self.assertEqual((comparison.signed_zero_mismatches,comparison.unexpected_zero),(1,1))

  def test_ordinary_finite_regressions_are_in_deterministic_dataset(self):
    data = cases(0)
    for a,b,scalar,modeled in ((0x3faf265d,0x3f3b64f5,0x3f803619,0x3f803618),
                              (0x3f9ab686,0x3fcc5bfa,0x3ff70211,0x3ff70212)):
      self.assertIn(('modeled_safe_mismatch',a,b,0),data)
      self.assertEqual(host_refs(a,b,0)[0],scalar)
      comparison = Comparison()
      comparison.add('modeled_safe_mismatch',(a,b,0),scalar,modeled)
      self.assertEqual((comparison.semantic_mismatches,comparison.max_ulp),(1,1))

  def test_build_requires_explicit_toolchain_environment(self):
    with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ',{},clear=True):
      with self.assertRaisesRegex(RuntimeError,'XDNA_PEANO and XDNA_AIECC'):
        build(pathlib.Path(tmp),False)

if __name__ == '__main__': unittest.main()
