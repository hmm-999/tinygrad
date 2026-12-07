#!/usr/bin/env python3
"""Run the experimental vector GEMM payloads in the XDNA LLM example.

An explicit --run is required. Remaining arguments are forwarded to
examples.xdna_llm with CPU verification always enabled, for example:
  python -m extra.xdna.vector_llm --run --model /tmp/smollm2-135m-instruct --tokens 4 --verify --profile /tmp/xdna-vector.json

The candidate has known numerical mismatches and failed full-model validation;
this is a diagnostic experiment, not a production backend mode.
"""
import argparse, os, pathlib, sys
from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

REPO = pathlib.Path(__file__).resolve().parents[2]
if __package__ in (None,''): sys.path.insert(0,str(REPO))
from extra.xdna.vector_bench import build
from tinygrad.runtime.ops_xdna import XDNAProgram

@contextmanager
def vector_gemm(artifacts:pathlib.Path, peano:str, aiecc:str):
  """Replace only validated GEMM payloads, restoring the constructor and mode on exit."""
  original = XDNAProgram.__init__
  @wraps(original)
  def initialize(program, *args, **kwargs):
    original(program,*args,**kwargs)
    if 'gemm' not in program.meta: return
    artifact = build(program.meta,'vector',artifacts,peano,aiecc)
    directory = pathlib.Path(artifact['directory'])
    pdi,instructions = (directory/'kernel.pdi').read_bytes(),(directory/'insts.bin').read_bytes()
    if not pdi or not instructions or len(instructions)%4: raise ValueError(f'invalid vector GEMM payload in {directory}')
    program.pdi,program.instructions = pdi,instructions
  with patch.object(XDNAProgram,'__init__',initialize), patch.dict(os.environ,{'XDNA_GEMM_MODE':'experimental-safe-vector'}):
    yield

def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,allow_abbrev=False)
  parser.add_argument('--run',action='store_true',help='explicitly run the experimental model on the NPU')
  parser.add_argument('--artifacts',type=pathlib.Path,default=pathlib.Path('/tmp/xdna_vector_llm_artifacts'),
                      help='directory for reproducible compiled artifacts and build manifests')
  args,remaining = parser.parse_known_args(argv)
  if not args.run: parser.error('pass --run to execute this experimental NPU model')
  peano,aiecc = os.environ.get('XDNA_PEANO'),os.environ.get('XDNA_AIECC')
  if not peano or not aiecc: parser.error('enter the repository Nix development shell')
  if remaining[:1] == ['--']: remaining = remaining[1:]
  if '--verify' not in remaining: remaining.append('--verify')
  from examples.xdna_llm import main as llm_main
  print('EXPERIMENT: vector GEMM payloads with mandatory CPU verification. Known accuracy failures; not a production backend mode.',
        flush=True)
  with vector_gemm(args.artifacts.resolve(),peano,aiecc), patch.object(sys,'argv',['examples.xdna_llm',*remaining]):
    return llm_main()

if __name__ == '__main__': main()
