"""One-token FP32 gated delta rule. One compute tile streams whole rows of the [H,V,K] state."""

_ROWS = 4

def _check_shape(heads:int, vdim:int, kdim:int):
  if not all(type(d) is int for d in (heads,vdim,kdim)) or (heads,vdim,kdim) != (16,128,128):
    raise ValueError('XDNA gated delta requires 16 heads with 128 values and 128 keys')

def delta_source(heads:int, vdim:int, kdim:int) -> str:
  _check_shape(heads,vdim,kdim)
  return f'''void delta_rows(const float *ctrl, const float *old, float *next, float *core, unsigned strip) {{
  const float *q = ctrl, *k = q + {kdim}, *v = k + {kdim};
  float decay = v[{vdim}], beta = v[{vdim+1}];
  int reset = v[{vdim+2}] != 0.0f;
  for (unsigned row = 0; row < {_ROWS}; ++row) {{
    float pred = 0.0f, out = 0.0f;
    for (unsigned j = 0; j < {kdim}; ++j) {{
      float decayed = (reset ? 0.0f : old[row*{kdim}+j]) * decay;
      next[row*{kdim}+j] = decayed;
      pred += decayed * k[j];
    }}
    float delta = (v[strip*{_ROWS}+row] - pred) * beta;
    for (unsigned j = 0; j < {kdim}; ++j) {{
      float updated = next[row*{kdim}+j] + delta*k[j];
      next[row*{kdim}+j] = updated;
      out += updated*q[j];
    }}
    core[row] = out;
  }}
}}'''

def delta_design(heads:int, vdim:int, kdim:int) -> str:
  _check_shape(heads,vdim,kdim)
  # Two independent shim streams in each direction. Controls stay resident while
  # each strip of old state is read, updated locally, and written once.
  count = 2*kdim+vdim+3
  size = heads*vdim*kdim
  ctrl,strip,values = f'memref<{count}xf32>',f'memref<{_ROWS*kdim}xf32>',f'memref<{_ROWS}xf32>'
  all_ctrl,all_state,all_core = f'memref<{heads*count}xf32>',f'memref<{size}xf32>',f'memref<{heads*vdim}xf32>'
  return f'''module {{
  aie.device(npu2_1col) {{
    %shim = aie.tile(0, 0)
    %tile = aie.tile(0, 2)
    func.func private @delta_rows({ctrl}, {strip}, {strip}, {values}, i32) attributes {{link_with = "kernel.o"}}
    aie.objectfifo @controls(%shim, {{%tile}}, 1 : i32) : !aie.objectfifo<{ctrl}>
    aie.objectfifo @old(%shim, {{%tile}}, 2 : i32) : !aie.objectfifo<{strip}>
    aie.objectfifo @next(%tile, {{%shim}}, 2 : i32) : !aie.objectfifo<{strip}>
    aie.objectfifo @coreout(%tile, {{%shim}}, 2 : i32) : !aie.objectfifo<{values}>
    aie.core(%tile) {{
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %heads = arith.constant {heads} : index
      %strips = arith.constant {vdim//_ROWS} : index
      %end = arith.constant 9223372036854775807 : index
      scf.for %call = %zero to %end step %one {{
        scf.for %h = %zero to %heads step %one {{
          %c = aie.objectfifo.acquire @controls(Consume, 1) : {ctrl}
          scf.for %s = %zero to %strips step %one {{
            %o = aie.objectfifo.acquire @old(Consume, 1) : {strip}
            %n = aie.objectfifo.acquire @next(Produce, 1) : {strip}
            %y = aie.objectfifo.acquire @coreout(Produce, 1) : {values}
            %i = arith.index_cast %s : index to i32
            func.call @delta_rows(%c, %o, %n, %y, %i) : ({ctrl}, {strip}, {strip}, {values}, i32) -> ()
            aie.objectfifo.release @old(Consume, 1)
            aie.objectfifo.release @next(Produce, 1)
            aie.objectfifo.release @coreout(Produce, 1)
          }}
          aie.objectfifo.release @controls(Consume, 1)
        }}
      }}
      aie.end
    }} {{stack_size = 8192 : i32}}
    aie.runtime_sequence(%c : {all_ctrl}, %o : {all_state}, %n : {all_state}, %y : {all_core}) {{
      aiex.npu.dma_memcpy_nd(%n[0,0,0,0][1,1,1,{size}][0,0,0,1]) {{metadata = @next, id = 2 : i64}} : {all_state}
      aiex.npu.dma_memcpy_nd(%y[0,0,0,0][1,1,1,{heads*vdim}][0,0,0,1]) {{metadata = @coreout, id = 3 : i64}} : {all_core}
      aiex.npu.dma_memcpy_nd(%c[0,0,0,0][1,1,1,{heads*count}][0,0,0,1]) {{metadata = @controls, id = 0 : i64}} : {all_ctrl}
      aiex.npu.dma_memcpy_nd(%o[0,0,0,0][1,1,1,{size}][0,0,0,1]) {{metadata = @old, id = 1 : i64}} : {all_state}
      aiex.npu.dma_wait {{symbol = @next}}
      aiex.npu.dma_wait {{symbol = @coreout}}
    }}
  }}
}}'''
