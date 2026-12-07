import ctypes, json, os, pathlib, shutil, statistics, struct, subprocess, tempfile, threading, unittest
from unittest.mock import patch
import numpy as np
from extra.xdna import vector_bench as bench
from tinygrad.renderer.xdna_gemm import gemm_layout

class TestXDNAVectorBench(unittest.TestCase):
  def test_float32_experiment_rejects_bf16_storage(self):
    meta = bench.metadata(1,576,1536)
    meta['gemm']['input_dtype'] = 'bfloat16'
    meta['size'] = gemm_layout(meta['gemm']['shape'],2)[-1]
    for p in meta['params'][:2]: p['buffer_size'] //= 2
    with self.assertRaisesRegex(ValueError,'float32 GEMM storage'): bench.vector_source(meta)
    with self.assertRaisesRegex(ValueError,'float32 GEMM storage'): bench.build(meta,'vector',pathlib.Path('/unused'),'unused','unused')

  def test_build_cache_requires_matching_source_and_intact_artifacts(self):
    def compile_artifacts(command, *, cwd, **kwargs):
      if command[0].endswith(('clang','clang++')): (cwd/'kernel.su').write_text('kernel\t128\tstatic\n')
      else:
        (cwd/'kernel.pdi').write_bytes(b'compiled pdi')
        (cwd/'insts.bin').write_bytes(b'inst')
    with tempfile.TemporaryDirectory() as tmp, patch.object(bench.subprocess,'run',side_effect=compile_artifacts) as compile_mock:
      root = pathlib.Path(tmp)
      meta = bench.metadata(1,576,1536)
      first = bench.build(meta,'vector',root,'/peano','/aiecc')
      self.assertEqual(compile_mock.call_count,2)
      # Another shape with the same packet layout may reuse the exact program.
      again = bench.build(bench.metadata(1,576,49152),'vector',root,'/peano','/aiecc')
      self.assertEqual(again,first)
      self.assertEqual(compile_mock.call_count,2)
      directory = pathlib.Path(first['directory'])
      (directory/'kernel.pdi').write_bytes(b'corrupt')
      self.assertEqual(bench.build(meta,'vector',root,'/peano','/aiecc'),first)
      self.assertEqual(compile_mock.call_count,4)
      (directory/'complete.json').write_text(json.dumps({**first,'artifact_hashes':{}}))
      bench.build(meta,'vector',root,'/peano','/aiecc')
      self.assertEqual(compile_mock.call_count,6)
      original = bench.vector_source(meta)
      with patch.object(bench,'vector_source',return_value=original+'\n// changed source\n'):
        changed = bench.build(meta,'vector',root,'/peano','/aiecc')
      self.assertNotEqual(changed['directory'],first['directory'])
      self.assertEqual(compile_mock.call_count,8)
      with patch.object(bench,'FLAGS',[*bench.FLAGS,'-fno-vectorize']):
        self.assertNotEqual(bench.build(meta,'vector',root,'/peano','/aiecc')['directory'],first['directory'])
      self.assertNotEqual(bench.build(meta,'vector',root,'/other-peano','/aiecc')['directory'],first['directory'])

  def test_cli_requires_explicit_run(self):
    artifact = {'directory':'unused','stack_bytes':128,'pdi_bytes':64}
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'XDNA_PEANO':'/peano','XDNA_AIECC':'/aiecc'}), \
         patch.object(bench,'build',return_value=artifact), patch.object(bench,'benchmark') as run, patch('builtins.print'):
      argv = ['vector_bench.py','--case','tail','--artifacts',tmp]
      with patch('sys.argv',argv): bench.main()
      run.assert_not_called()
      with patch('sys.argv',[*argv,'--run']): bench.main()
      run.assert_called_once()

  def _fake_benchmark(self, *, stale=False, nan=False):
    calls, saved = [],{}
    class Raw:
      def __init__(self,**kwargs): self.lock,self.mode = threading.Lock(),None
      def __enter__(self): return self
      def __exit__(self,*args): pass
      def alloc(self,size): return object()
      def load(self,pdi,inst): self.mode = pdi.decode()
    def gemm(program,args,wait,timeout):
      m,n,k = program.meta['gemm']['shape']
      a,b,out = (np.ctypeslib.as_array((ctypes.c_float*count).from_address(ptr)).reshape(shape)
                 for ptr,count,shape in zip(args,(m*k,k*n,m*n),((m,k),(k,n),(m,n))))
      mode = program.dev.raw.mode
      calls.append((mode,a.copy(),b.copy()))
      if mode not in saved: saved[mode] = a@b
      out[:] = np.nan if nan else saved[mode] if stale else a@b
      return 0.01
    with tempfile.TemporaryDirectory() as tmp, patch.object(bench,'CASES',{'small':(2,3,5)}), \
         patch('tinygrad.runtime.support.xdna.XDNA',Raw), patch('tinygrad.runtime.ops_xdna.XDNAProgram._gemm',gemm), patch('builtins.print'):
      root = pathlib.Path(tmp)
      artifacts = {'small':{}}
      for mode in ('scalar','vector'):
        directory = root/mode
        directory.mkdir()
        (directory/'kernel.pdi').write_bytes(mode.encode())
        (directory/'insts.bin').write_bytes(b'inst')
        artifacts['small'][mode] = {'directory':str(directory)}
      results = bench.benchmark(['small'],artifacts,root,warmups=1,repeats=3)
      self.assertEqual(json.loads((root/'results.json').read_text()),results)
    return results[0],calls

  def test_benchmark_samples_and_fresh_inputs(self):
    result,calls = self._fake_benchmark()
    self.assertEqual([mode for mode,_,_ in calls],['scalar','vector','scalar','vector','vector','scalar','scalar','vector','vector','scalar'])
    for mode in ('scalar','vector'):
      samples = result['samples'][mode]
      self.assertEqual(len(samples),3)
      for field,median in result['medians'][mode].items():
        self.assertEqual(median,statistics.median(sample[field] for sample in samples))
      self.assertEqual(result['vs_cpu'][mode]['max_abs'],0.)
      self.assertEqual(result['fresh_input_vs_cpu'][mode]['max_abs'],0.)
    for _,a,b in calls[:8]:
      np.testing.assert_array_equal(a,calls[0][1])
      np.testing.assert_array_equal(b,calls[0][2])
    self.assertFalse(np.array_equal(calls[-1][1],calls[0][1]))
    self.assertFalse(np.array_equal(calls[-1][2],calls[0][2]))

  def test_benchmark_rejects_stale_results_and_nans(self):
    for kwargs in ({'stale':True},{'nan':True}):
      with self.subTest(kwargs=kwargs), self.assertRaises(AssertionError): self._fake_benchmark(**kwargs)

  def test_subvector_fallback_preserves_packet_protocol(self):
    compiler = os.environ.get('CC') or shutil.which('clang') or shutil.which('cc')
    if compiler is None: self.skipTest('host C++ compiler unavailable')
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      # tn<32 must compile and run without any target intrinsics. Execute the
      # generated fallback on the CPU, including persistent partial sums/noops.
      (root/'aie2pintrin.h').write_text('')
      for columns in (1,7,31):
        with self.subTest(columns=columns):
          meta = bench.metadata(5,2,columns)
          tm,tn,tk,aoff,boff,size = gemm_layout(meta['gemm']['shape'])
          source,library = root/f'kernel{columns}.cpp',root/f'kernel{columns}.so'
          source.write_text(bench.vector_source(meta))
          subprocess.run([compiler,'-O2','-shared','-fPIC','-nostdlib','-ffreestanding','-fno-builtin','-ffp-contract=off',
                          '-I',str(root),str(source),'-o',str(library)],check=True,capture_output=True)
          kernel = ctypes.CDLL(str(library)).tinygrad_kernel
          kernel.argtypes = [ctypes.c_void_p,ctypes.c_void_p]
          kernel.restype = None
          inp,out = bytearray([0xa5])*(size+128),bytearray([0xa5])*(size+128)
          inp_address = ctypes.addressof((ctypes.c_ubyte*len(inp)).from_buffer(inp))+64
          out_address = ctypes.addressof((ctypes.c_ubyte*len(out)).from_buffer(out))+64
          acc = np.zeros((tm,tn),dtype=np.float32)
          rows,cols = tm-1,max(1,tn-1)
          for i,header in enumerate(((rows,cols,tk,1),(0,0,0,0),(rows,cols,tk,0),(rows,cols,tk,1))):
            inp[64:64+size] = bytes(size)
            struct.pack_into('<4I',inp,64,*header)
            a = (np.arange(tm*tk,dtype=np.float32).reshape(tm,tk)+i)%5-2
            b = (np.arange(tk*tn,dtype=np.float32).reshape(tk,tn)+i)%7-3
            inp[64+aoff:64+aoff+a.nbytes] = a.tobytes()
            inp[64+boff:64+boff+b.nbytes] = b.tobytes()
            if header[3]: acc.fill(0)
            if header[0]: acc[:rows,:cols] += a[:rows]@b[:,:cols]
            before = bytes(inp)
            out[64:64+size] = bytes([0xa5])*size
            kernel(inp_address,out_address)
            expected = np.zeros(size//4,dtype=np.float32)
            if header[0]: expected[:tm*tn].reshape(tm,tn)[:rows,:cols] = acc[:rows,:cols]
            np.testing.assert_array_equal(np.frombuffer(out,dtype=np.float32,count=size//4,offset=64),expected)
            self.assertEqual(bytes(inp),before)
            self.assertEqual(out[:64],bytearray([0xa5])*64)
            self.assertEqual(out[64+size:],bytearray([0xa5])*64)

if __name__ == '__main__': unittest.main()
