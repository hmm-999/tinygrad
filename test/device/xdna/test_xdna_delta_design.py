import ast, re, unittest
from tinygrad.renderer.xdna_delta_design import delta_design

class TestXDNADeltaDesign(unittest.TestCase):
  def test_four_core_dma_order(self):
    design = delta_design(16,128,128,cores=4)
    self.assertEqual(design.count('aie.core('),4)
    # Old state is split four ways and returned in two pairs. Check every row
    # offset in one head so an in-place output can only overwrite its own input.
    ins, = re.findall(r'link \[@old\] -> \[@old0, @old1, @old2, @old3\] \(\[\] (\[.*?\])\)',design)
    outs, = re.findall(r'link \[@next0, @next2\] -> \[@next\] \((\[.*?\]) \[\]\)',design)
    read,write = ast.literal_eval(ins),ast.literal_eval(outs)
    for group in range(8):
      for lane in range(4):
        for row in range(4):
          base = group*16*128
          self.assertEqual(base+read[lane]+row*128,((group*4+lane)*4+row)*128)
          self.assertEqual(base+write[lane//2]+(lane%2*4+row)*128,base+read[lane]+row*128)
    self.assertIn('aie.objectfifo @next1(%tile1, {%tile0}',design)
    self.assertIn('aie.objectfifo @next3(%tile3, {%tile2}',design)
    self.assertIn('aie.objectfifo @coreout(%tile0, {%shim}',design)
    for lane in range(1,4): self.assertIn(f'aie.objectfifo @values{lane}(%tile{lane}, {{%tile{lane-1}}}',design)
    for n in (0,2,3,5,True):
      with self.subTest(cores=n), self.assertRaises(ValueError): delta_design(16,128,128,cores=n)
