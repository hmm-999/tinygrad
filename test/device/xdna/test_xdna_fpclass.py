import ctypes, json, os, pathlib, shutil, subprocess, tempfile, unittest
from tinygrad import dtypes
from test.device.xdna.test_xdna_bf16 import elementwise

def fpclass_program():
  def classify(x):
    nan,pos,neg = x.ne(x),x.eq(float('inf')),x.eq(float('-inf'))
    return nan.cast(dtypes.uint32)+pos.cast(dtypes.uint32)*2+neg.cast(dtypes.uint32)*4+(pos|neg|nan).logical_not().cast(dtypes.uint32)*8
  return elementwise(dtypes.uint32,[dtypes.float32],classify,12)

class TestXDNAFPClass(unittest.TestCase):
  @unittest.skipUnless(shutil.which('clang'),'host clang required for generated C check')
  def test_generated_classification_preserves_ieee_classes(self):
    program = fpclass_program()
    source = json.loads(program.src[2].arg)['source']
    with tempfile.TemporaryDirectory() as directory:
      library = str(pathlib.Path(directory)/'fpclass.so')
      subprocess.run(['clang','-O2','-shared','-fPIC','-x','c','-','-o',library],input=source,text=True,check=True,capture_output=True)
      run = getattr(ctypes.CDLL(library),program.src[0].arg.function_name)
      words = (ctypes.c_uint32*12)(0,0x80000000,1,0x80000001,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00001,0xffc00001,0x7f800001,0xff800001)
      result = (ctypes.c_uint32*12)()
      run(result,words)
      self.assertEqual(list(result),[8,8,8,8,8,8,2,4,1,1,1,1])

  @unittest.skipUnless(os.getenv('XDNA_PEANO'),'Nix dev shell required for AIE2P backend check')
  def test_combined_classification_compiles_for_peano(self):
    program = elementwise(dtypes.float32,[dtypes.float32],lambda x:(x.eq(float('inf'))|x.eq(float('-inf'))).where(0.,x),12)
    source = json.loads(program.src[2].arg)['source']
    with tempfile.TemporaryDirectory() as directory:
      subprocess.run([str(pathlib.Path(os.environ['XDNA_PEANO'])/'bin/clang'),'--target=aie2p-none-unknown-elf','-O2','-ffreestanding','-fno-builtin',
                      '-x','c','-','-c','-o',str(pathlib.Path(directory)/'fpclass.o')],input=source,text=True,check=True,capture_output=True)
