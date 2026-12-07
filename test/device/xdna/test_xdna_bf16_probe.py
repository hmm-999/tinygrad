import pathlib, struct, tempfile, unittest
from unittest.mock import patch
from extra.xdna.bf16_probe import GUARD_CHECKS, MAX_K, N, SIZE, bf16_bits, build, cases, diagnostic_exit, guard_eligible, guarded
from extra.xdna.bf16_probe import host_reduce, pack, packets, widen
from extra.xdna.fp32_probe import Comparison, fpclass, from_bits, host_refs

class TestXDNABF16Probe(unittest.TestCase):
  def test_bf16_conversion_and_explicit_subnormal_policy(self):
    self.assertEqual(bf16_bits(from_bits(0x3f808000)),0x3f80)  # tie to even
    self.assertEqual(bf16_bits(from_bits(0x3f818000)),0x3f82)
    self.assertEqual(bf16_bits(from_bits(0x7f7fffff)),0x7f80)
    self.assertEqual(bf16_bits(from_bits(0xffc00001)),0xffc0)
    self.assertEqual(widen(0x8000),0x80000000)
    self.assertEqual(widen(0x8001),0x80010000)
    self.assertEqual(widen(0x8001,True),0x80000000)
    self.assertEqual(widen(0x8080,True),0x80800000)

  def test_reference_preserves_product_underflow_and_reduction_order(self):
    self.assertEqual(host_refs(widen(0x80),widen(0x3f00),0)[0],0x00400000)
    self.assertEqual(host_reduce((1,),(0x7f00,),0),0x3c800000)  # 2^-133 * 2^127 = 2^-6
    self.assertEqual(host_reduce((1,),(0x7f00,),0,True),0)
    self.assertEqual(host_reduce((0x4b80,0x3f80,0xcb80,0x3f80),(0x3f80,)*4,0),0x3f800000)

  def test_packet_uses_16_bit_inputs_and_32_bit_accumulator(self):
    row = ('test',(0x3f80,0x8000,0x7f81,0x80),(0xbf80,1,0x7f80,0x7f),0x3f800001)
    packet = pack([row],12,42)
    self.assertEqual(len(packet),SIZE)
    self.assertEqual(struct.unpack_from('<III',packet),(12,42,MAX_K))
    for k in range(MAX_K):
      self.assertEqual(struct.unpack_from('<H',packet,64+2*k*N)[0],row[1][k])
      self.assertEqual(struct.unpack_from('<H',packet,64+2*MAX_K*N+2*k*N)[0],row[2][k])
      self.assertEqual(packet[64+2*k*N+2:64+2*(k+1)*N],bytes(2*(N-1)))
    self.assertEqual(struct.unpack_from('<I',packet,64+4*MAX_K*N)[0],row[3])
    for rows in ([],[row]*33,[row,('bad',(1,),(1,),0)]):
      with self.assertRaises(ValueError): pack(rows,0,0)

  def test_packets_preserve_all_cases_with_uniform_reduction_length(self):
    data = cases(2)
    groups = list(packets(data))
    self.assertCountEqual([row for chunk in groups for row in chunk],data)
    self.assertTrue(all(1<=len(chunk)<=N and len({len(row[1]) for row in chunk})==1 for chunk in groups))
    self.assertIn(('product_subnormal',(0x80,),(0x3f00,),0),data)
    self.assertIn(('subnormal_becomes_normal',(1,),(0x7f00,),0),data)
    self.assertIn(('negative_zero',(0x8000,),(0x3f80,),0x80000000),data)

  def test_build_requires_explicit_toolchain_environment(self):
    with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ',{},clear=True):
      with self.assertRaisesRegex(RuntimeError,'XDNA_PEANO and XDNA_AIECC'): build(pathlib.Path(tmp),False)

  def test_guard_boundaries_exclude_unsafe_values_and_check_all_reduction_terms(self):
    for sign in (0,0x8000):
      for word in (0x2000,0x2001,0x3f80,0x5f7e,0x5f7f): self.assertTrue(guarded((word^sign,),(0x3f80,)))
      for word in (0,1,0x80,0x1fff,0x5f80,0x7f7f,0x7f80,0x7fc1): self.assertFalse(guarded((word^sign,),(0x3f80,)))
    a,b = (0x3f80,0x1fff,0x3f80,0x3f80),(0x3f80,)*4
    self.assertTrue(guard_eligible('native_mul_vs_scalar',a,b))
    self.assertFalse(guard_eligible('native_reduce_vs_scalar',a,b))

  def test_guard_dataset_covers_normal_product_bounds_and_special_initial_accumulators(self):
    data = cases(0)
    admitted = [row for row in data if row[0].startswith('guard_') and guarded(row[1],row[2])]
    self.assertTrue(admitted)
    self.assertEqual({row[3] for row in admitted if row[0]=='guard_initial_special'},
                     {0,0x80000000,1,0x80000001,0x7fffff,0x800000,0x3f800000,0xbf800000,
                      0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00001,0xffc12345})
    for _,a,b,_ in admitted:
      for x,y in zip(a,b): self.assertEqual(fpclass(host_refs(widen(x),widen(y),0)[0]),'normal')
    sweep = [row for row in cases(0,guard_sweep=True) if row[0]=='guard_sweep']
    self.assertEqual(len(sweep),65536*4)
    self.assertEqual({row[1][0] for row in sweep},set(range(65536)))
    self.assertEqual({row[2][0] for row in sweep},{0x2000,0x3f80,0x3f81,0x5f7f})

  def test_guard_failure_is_distinct_from_expected_out_of_guard_diagnostics(self):
    good = {name:Comparison().report() for name in GUARD_CHECKS}
    modes = {'default':{'comparisons':{name:dict(cmp) for name,cmp in good.items()},'guard_comparisons':good}}
    self.assertEqual(diagnostic_exit(modes),0)
    modes['default']['comparisons']['native_mul_vs_scalar']['semantic_mismatches'] = 1
    self.assertEqual(diagnostic_exit(modes),2)
    modes['default']['guard_comparisons']['native_reduce_vs_scalar']['semantic_mismatches'] = 1
    self.assertEqual(diagnostic_exit(modes),3)

if __name__ == '__main__': unittest.main()
