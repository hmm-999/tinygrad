import ctypes, json, os, pathlib, shutil, subprocess, tempfile, threading, unittest
from unittest.mock import patch
from extra.xdna import window_bench as bench

class TestXDNAWindowBench(unittest.TestCase):
  def test_actual_rendered_kernels_with_production_host_staging(self):
    compiler = os.environ.get('CC') or shutil.which('clang') or shutil.which('cc')
    if compiler is None: self.skipTest('host C compiler unavailable')
    class Packet:
      def __init__(self,size): self.size,self.data = size,bytearray(size)
      def write(self,data):
        if len(data) > self.size: raise AssertionError('packet exceeds its BO allocation')
        self.data = bytearray(data)
      def read(self,size): return bytes(self.data[:size])
    kernels = {}
    class Raw:
      def __init__(self,**kwargs): self.lock,self.current = threading.RLock(),None
      def __enter__(self): return self
      def __exit__(self,*args): pass
      def alloc(self,size): return Packet(size)
      def load(self,pdi,instructions): self.current = kernels[pdi]
      def run(self,buffers,timeout_ms):
        function,size,batch = self.current
        inp,out = buffers
        if len(inp.data) != size*batch or len(out.data) != size*batch: raise AssertionError('DMA batch size mismatch')
        src = ctypes.addressof((ctypes.c_ubyte*len(inp.data)).from_buffer(inp.data))
        dst = ctypes.addressof((ctypes.c_ubyte*len(out.data)).from_buffer(out.data))
        for slot in range(batch): function(src+slot*size,dst+slot*size)
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'XDNA_PEANO':'/unused','XDNA_AIECC':'/unused'}):
      root = pathlib.Path(tmp)
      artifacts,params = {},{}
      for case in bench.CASES:
        spec,params[case] = bench.render_case(case)
        self.assertEqual(spec['batch'],16 if case == 'attention' else 6)
        source = root/f'{case}.c'
        library = root/f'{case}.so'
        source.write_text(spec['source'])
        subprocess.run([compiler,'-O2','-shared','-fPIC','-nostdlib','-ffreestanding','-fno-builtin','-ffp-contract=off',
                        str(source),'-o',str(library)],check=True,capture_output=True)
        function = ctypes.CDLL(str(library)).tinygrad_kernel
        function.argtypes,function.restype = [ctypes.c_void_p,ctypes.c_void_p],None
        artifacts[case] = {}
        for batch in (1,16):
          directory = root/f'{case}-{batch}'
          directory.mkdir()
          pdi = f'{case}-{batch}'.encode()
          (directory/'kernel.pdi').write_bytes(pdi)
          (directory/'insts.bin').write_bytes(b'fake')
          kernels[pdi] = function,spec['size'],batch
          artifacts[case][batch] = {'directory':str(directory),'production_batch':spec['batch'],
                                   'meta':{key:value for key,value in {**spec,'batch':batch}.items() if key != 'source'}}
      with patch('tinygrad.runtime.support.xdna.XDNA',Raw), patch('builtins.print'):
        results = bench.benchmark(list(bench.CASES),artifacts,params,root,warmups=1,repeats=2)
      self.assertEqual(json.loads((root/'results.json').read_text()),json.loads(json.dumps(results)))
      for result in results:
        self.assertEqual(result['windows'],576 if result['case'] == 'attention' else 6)
        for batch in (1,16):
          self.assertEqual(len(result['samples'][batch]),2)
          for sample in [*result['samples'][batch],result['fresh_inputs'][batch]]:
            self.assertEqual(sample['submissions'],(result['windows']+batch-1)//batch)
            self.assertLessEqual(sample['max_abs_vs_cpu'],2e-4)

if __name__ == '__main__': unittest.main()
