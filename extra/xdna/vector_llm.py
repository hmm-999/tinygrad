#!/usr/bin/env python3
"""Run the experimental vector GEMM payloads in the XDNA LLM example.

An explicit --run is required. Remaining arguments are forwarded to
examples.xdna_llm with CPU verification always enabled, for example:
  python -m extra.xdna.vector_llm --run --model /tmp/smollm2-135m-instruct --tokens 4 --verify --profile /tmp/xdna-vector.json

The candidate has known numerical mismatches and failed full-model validation;
this is a diagnostic experiment, not a production backend mode.
--manifest PATH records selected payload hashes before execution and retains
the forwarded model arguments and completed/failed status for later diagnosis.
"""
import argparse, hashlib, json, os, pathlib, sys, tempfile
from contextlib import contextmanager, nullcontext
from functools import wraps
from unittest.mock import patch

REPO = pathlib.Path(__file__).resolve().parents[2]
if __package__ in (None,''): sys.path.insert(0,str(REPO))
from extra.xdna.vector_bench import build
from tinygrad.runtime.ops_xdna import XDNAProgram

class RunManifest:
  def __init__(self, path:pathlib.Path, argv:list[str], peano:str, aiecc:str):
    self.path,self.seen = path,set()
    self.data = {'schema_version':1,'status':'running','model_argv':argv,'toolchain':{'peano':peano,'aiecc':aiecc},'artifacts':[]}

  def save(self):
    self.path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=self.path.parent,prefix=self.path.name+'.',suffix='.tmp',delete=False) as stream:
      temporary = pathlib.Path(stream.name)
      try:
        stream.write(json.dumps(self.data,indent=2)+'\n')
        stream.close()
        temporary.replace(self.path)
      finally: temporary.unlink(missing_ok=True)

  def record(self, artifact:dict, pdi:bytes, instructions:bytes):
    # Hash the bytes assigned to the program, rather than trusting cached hashes.
    hashes = {name:hashlib.sha256(data).hexdigest() for name,data in (('kernel.pdi',pdi),('insts.bin',instructions))}
    source_hash = hashlib.sha256((pathlib.Path(artifact['directory'])/'kernel.cpp').read_bytes()).hexdigest()
    key = (artifact['fingerprint'],source_hash,*hashes.values())
    if key in self.seen: return
    self.data['artifacts'].append({'directory':artifact['directory'],'build_fingerprint':artifact['fingerprint'],
                                  'source_sha256':source_hash,'payload_sha256':hashes,
                                  'payload_bytes':{'kernel.pdi':len(pdi),'insts.bin':len(instructions)},'commands':artifact['commands']})
    self.save()
    self.seen.add(key)

  def __enter__(self):
    self.save()
    return self

  def __exit__(self, kind, error, traceback):
    self.data['status'] = 'failed' if error is not None else 'completed'
    if error is not None: self.data['error_type'] = type(error).__name__
    try: self.save()
    except OSError as failure:
      if error is None: raise
      error.add_note(f'Could not update vector run manifest: {failure}')

@contextmanager
def vector_gemm(artifacts:pathlib.Path, peano:str, aiecc:str, manifest:RunManifest|None=None):
  """Replace only validated GEMM payloads, restoring the constructor and mode on exit."""
  original = XDNAProgram.__init__
  @wraps(original)
  def initialize(program, *args, **kwargs):
    original(program,*args,**kwargs)
    if 'gemm' not in program.meta or program.meta['gemm'].get('input_dtype') == 'bfloat16': return
    artifact = build(program.meta,'vector',artifacts,peano,aiecc)
    directory = pathlib.Path(artifact['directory'])
    pdi,instructions = (directory/'kernel.pdi').read_bytes(),(directory/'insts.bin').read_bytes()
    if not pdi or not instructions or len(instructions)%4: raise ValueError(f'invalid vector GEMM payload in {directory}')
    if manifest is not None: manifest.record(artifact,pdi,instructions)
    program.pdi,program.instructions = pdi,instructions
  with patch.object(XDNAProgram,'__init__',initialize), patch.dict(os.environ,{'XDNA_GEMM_MODE':'experimental-safe-vector'}):
    yield

def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,allow_abbrev=False)
  parser.add_argument('--run',action='store_true',help='explicitly run the experimental model on the NPU')
  parser.add_argument('--artifacts',type=pathlib.Path,default=pathlib.Path('/tmp/xdna_vector_llm_artifacts'),
                      help='directory for reproducible compiled artifacts and build manifests')
  parser.add_argument('--manifest',type=pathlib.Path,help='incremental JSON record of selected payload hashes and run status')
  args,remaining = parser.parse_known_args(argv)
  if not args.run: parser.error('pass --run to execute this experimental NPU model')
  peano,aiecc = os.environ.get('XDNA_PEANO'),os.environ.get('XDNA_AIECC')
  if not peano or not aiecc: parser.error('enter the repository Nix development shell')
  if remaining[:1] == ['--']: remaining = remaining[1:]
  if '--verify' not in remaining: remaining.append('--verify')
  from examples.xdna_llm import main as llm_main
  print('EXPERIMENT: vector GEMM payloads with mandatory CPU verification. Known accuracy failures; not a production backend mode.',
        flush=True)
  model_argv = ['examples.xdna_llm',*remaining]
  tracker = RunManifest(args.manifest.resolve(),model_argv,peano,aiecc) if args.manifest else nullcontext(None)
  with tracker as manifest, vector_gemm(args.artifacts.resolve(),peano,aiecc,manifest), patch.object(sys,'argv',model_argv):
    return llm_main()

if __name__ == '__main__': main()
