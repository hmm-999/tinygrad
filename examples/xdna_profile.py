"""Opt-in wall-clock profiling for the synchronous raw XDNA runtime.

raw_run_s includes buffer synchronization, submission, and waiting; it is not
device-only kernel time. other_program_s includes packing, copies, checks, and
Python control flow. other_inference_s includes graph preparation, compilation,
and work outside XDNAProgram. All measurements include profiler overhead.
gemm_input_dtypes and gemm_compute_tiles count observed GEMM invocations by
compiled input dtype and tile count, including failures on the phase's owner thread.
direct_gemm_calls counts invocations of the three-buffer DMA schedule.
Other devices retain whole-phase timing/validation only; the XDNA categories
remain empty and do not describe GPU kernel or dispatch time.
"""
import json, pathlib, threading, time
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch
from tinygrad.renderer.xdna_gemm import gemm_layout
from tinygrad.runtime import ops_xdna
from tinygrad.runtime.ops_xdna import XDNAProgram
from tinygrad.runtime.support.xdna import XDNA

CATEGORIES = ('gemm','matvec','q4k_gemv','q8_gemv','gated_delta','pointwise','gather','window','generic')

class XDNAProfile:
  def __init__(self, path:pathlib.Path, metadata:dict, *, profile_packing:bool=False):
    self.path,self.active,self.profile_packing = path,False,profile_packing
    self.report = {'schema_version':1, 'metadata':metadata, 'timing':'host wall-clock seconds, including profiler overhead',
                   'definitions':{'raw_run_s':'buffer synchronization, command submission, completion wait, and status checking',
                                  'other_program_s':'program wall time minus raw.load and raw.run; packing, copies, checks, and control flow',
                                  'other_inference_s':'phase wall time minus program calls; graph preparation, compilation, and other inference work',
                                  'status':'timed execution status; validation.status separately records the untimed CPU comparison'},
                   'phases':[]}
    if profile_packing:
      self.report['definitions']['bf16_packing'] = ('Successful source packs in dense BF16 GEMMs on the phase owner thread. '
        'source_bytes counts bytes read from active source elements, including repeated reads. wall_s times the packing helper. '
        'Subsequent contiguous panel-to-packet copies contribute to other_program_s.')

  def record_validation(self, status:str, *, rtol:float|None=None, atol:float|None=None, max_error:float|None=None,
                        token_match:bool|None=None, error:BaseException|None=None):
    try:
      if self.active or not self.report['phases']: raise RuntimeError('validation requires a completed XDNA profiling phase')
      if status not in ('not_checked','passed','failed'): raise ValueError('invalid XDNA validation status')
      validation = {'status':status,'rtol':rtol,'atol':atol,'max_error':max_error,'token_match':token_match}
      if error is not None: validation['error'] = type(error).__name__
      self.report['phases'][-1]['validation'] = validation
      self.path.write_text(json.dumps(self.report,indent=2)+'\n')
    except Exception as exc:
      if error is None: raise
      error.add_note(f'Could not save XDNA validation: {exc}')

  @contextmanager
  def phase(self, name:str, **metadata):
    if self.active: raise RuntimeError('XDNA profiling phases cannot overlap')
    self.active = True
    owner,current = threading.get_ident(),None
    gemm_input_dtypes:dict[str,int] = {}
    gemm_compute_tiles:dict[str,int] = {}
    phase = {'name':name, **metadata, 'status':'ok', 'validation':{'status':'not_checked'}, 'categories':{
      category:{'calls':0,'failures':0,'wall_s':0.0,'raw_load_calls':0,'raw_load_s':0.0,'raw_run_calls':0,'raw_run_s':0.0}
      for category in CATEGORIES}}
    packing_layout = None
    if self.profile_packing:
      phase['bf16_packing'] = {kind:{'calls':0,'source_bytes':0,'wall_s':0.0} for kind in ('activation_rectangle','weight_rectangle','weight_panel')}
    program_call = XDNAProgram.__call__

    @wraps(program_call)
    def call(program, *args, **kwargs):
      nonlocal current,packing_layout
      if threading.get_ident() != owner: return program_call(program,*args,**kwargs)
      category = next((kind for kind in CATEGORIES[:-1] if kind in program.meta),'generic')
      input_dtype = program.meta['gemm'].get('input_dtype','float32') if category == 'gemm' else None
      previous_layout = packing_layout
      if self.profile_packing:
        packing_layout = None
        if input_dtype == 'bfloat16':
          g = program.meta['gemm']
          packing_layout = gemm_layout(g['shape'],2,g.get('tile_k',64))[3:]  # packet offsets for A and B, followed by packet size
      previous,current = current,phase['categories'][category]
      start = time.perf_counter()
      try: return program_call(program,*args,**kwargs)
      except BaseException:
        current['failures'] += 1
        raise
      finally:
        current['wall_s'] += time.perf_counter()-start
        current['calls'] += 1
        if input_dtype is not None:
          gemm_input_dtypes[input_dtype] = gemm_input_dtypes.get(input_dtype,0)+1
          if program.meta.get('direct_gemm'): phase['direct_gemm_calls'] = phase.get('direct_gemm_calls',0)+1
          tiles = str(program.meta['gemm'].get('compute_tiles',1))
          gemm_compute_tiles[tiles] = gemm_compute_tiles.get(tiles,0)+1
        current = previous
        packing_layout = previous_layout

    def raw_call(original, prefix):
      @wraps(original)
      def wrapped(raw, *args, **kwargs):
        if threading.get_ident() != owner or current is None: return original(raw,*args,**kwargs)
        start = time.perf_counter()
        try: return original(raw,*args,**kwargs)
        finally:
          current[prefix+'_s'] += time.perf_counter()-start
          current[prefix+'_calls'] += 1
      return wrapped

    error = None
    try:
      with patch.object(XDNAProgram,'__call__',call), patch.object(XDNA,'load',raw_call(XDNA.load,'raw_load')), \
           patch.object(XDNA,'run',raw_call(XDNA.run,'raw_run')), ExitStack() as hooks:
        if self.profile_packing:
          rectangle,panel = ops_xdna.pack_rectangle,ops_xdna.pack_bf16_panel
          def timed_pack(kind,source_bytes,fn,args):
            start = time.perf_counter()
            result = fn(*args)
            elapsed = time.perf_counter()-start
            stats = phase['bf16_packing'][kind]
            stats['calls'] += 1
            stats['source_bytes'] += source_bytes
            stats['wall_s'] += elapsed
            return result
          @wraps(rectangle)
          def pack_rectangle(packet,offset,address,rows,cols,row_stride,col_stride,pitch,itemsize=4):
            args = packet,offset,address,rows,cols,row_stride,col_stride,pitch,itemsize
            if packing_layout is not None and threading.get_ident() == owner and itemsize == 2:
              aoff,boff,size = packing_layout
              local_offset = offset%size
              if local_offset in (aoff,boff):
                return timed_pack('activation_rectangle' if local_offset == aoff else 'weight_rectangle',rows*cols*itemsize,rectangle,args)
            return rectangle(*args)
          @wraps(panel)
          def pack_panel(address,k,cols,pitch):
            if packing_layout is not None and threading.get_ident() == owner:
              return timed_pack('weight_panel',k*cols*2,panel,(address,k,cols,pitch))
            return panel(address,k,cols,pitch)
          hooks.enter_context(patch.object(ops_xdna,'pack_rectangle',pack_rectangle))
          hooks.enter_context(patch.object(ops_xdna,'pack_bf16_panel',pack_panel))
        start = time.perf_counter()
        try: yield
        finally: phase['wall_s'] = time.perf_counter()-start
    except BaseException as exc:
      phase['status'],phase['error'] = 'error',type(exc).__name__
      error = exc
      raise
    finally:
      self.active = False
      # Keep the measurements from a failed invocation, after restoring every hook.
      if 'wall_s' in phase:
        if gemm_input_dtypes: phase.update(gemm_input_dtypes=gemm_input_dtypes,gemm_compute_tiles=gemm_compute_tiles)
        for category in phase['categories'].values():
          category['other_program_s'] = category['wall_s']-category['raw_load_s']-category['raw_run_s']
        phase['program_wall_s'] = sum(category['wall_s'] for category in phase['categories'].values())
        phase['other_inference_s'] = phase['wall_s']-phase['program_wall_s']
        self.report['phases'].append(phase)
        try:
          self.path.write_text(json.dumps(self.report,indent=2)+'\n')
          device = self.report['metadata'].get('device','XDNA')
          print(f"{device} profile {name}: {phase['wall_s']:.3f}s total, {phase['other_inference_s']:.3f}s outside XDNA programs",flush=True)
          for name,category in phase['categories'].items():
            if not category['calls']: continue
            print(f"  {name}: {category['calls']} calls, {category['wall_s']:.3f}s wall, "
                  f"load {category['raw_load_s']:.3f}s/{category['raw_load_calls']}, "
                  f"run {category['raw_run_s']:.3f}s/{category['raw_run_calls']}, other {category['other_program_s']:.3f}s",flush=True)
          for kind,stats in phase.get('bf16_packing',{}).items():
            if stats['calls']:
              print(f"  BF16 {kind}: {stats['wall_s']:.3f}s packing {stats['source_bytes']:,} source bytes in {stats['calls']:,} calls",flush=True)
        except Exception as exc:
          if error is None: raise
          error.add_note(f'Could not save XDNA profile: {exc}')
