"""One-token FP32 gated delta rule. One column streams independent rows of the [H,V,K] state."""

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

def delta_design(heads:int, vdim:int, kdim:int, cores:int=1) -> str:
  _check_shape(heads,vdim,kdim)
  if type(cores) is not int or cores not in (1,4): raise ValueError('XDNA gated delta requires one or four cores')
  # A memory-tile object contains adjacent four-row strips, one per core. It joins
  # updated strips in the same order. A new strip depends on its complete old strip.
  count = 2*kdim+vdim+3
  size = heads*vdim*kdim
  ctrl,strip,values = f'memref<{count}xf32>',f'memref<{_ROWS*kdim}xf32>',f'memref<{cores*_ROWS}xf32>'
  next_strip = strip if cores==1 else f'memref<{2*_ROWS*kdim}xf32>'
  all_ctrl,all_state,all_core = f'memref<{heads*count}xf32>',f'memref<{size}xf32>',f'memref<{heads*vdim}xf32>'
  tiles = [f'%tile{i}' for i in range(cores)]
  layout = [f'    {tile} = aie.tile(0, {2+i})' for i,tile in enumerate(tiles)]
  layout += [f'    aie.objectfifo @controls(%shim, {{{", ".join(tiles)}}}, 1 : i32) : !aie.objectfifo<{ctrl}>',
             f'    aie.objectfifo @coreout({tiles[0]}, {{%shim}}, 2 : i32) : !aie.objectfifo<{values}>']
  peer = '%mem' if cores>1 else '%shim'
  old = [f'@old{i}' if cores>1 else '@old' for i in range(cores)]
  new = [f'@next{i}' if cores>1 else '@next' for i in range(cores)]
  if cores>1:
    band = f'memref<{cores*_ROWS*kdim}xf32>'
    layout += ['    %mem = aie.tile(0, 1)',
               f'    aie.objectfifo @old(%shim, {{%mem}}, 2 : i32) : !aie.objectfifo<{band}>',
               f'    aie.objectfifo @next(%mem, {{%shim}}, 2 : i32) : !aie.objectfifo<{band}>']
  for i,tile in enumerate(tiles):
    layout += [f'    aie.objectfifo {old[i]}({peer}, {{{tile}}}, 2 : i32) : !aie.objectfifo<{strip}>',
               f'    aie.objectfifo {new[i]}({tile}, {{{tiles[i-1] if i%2 else peer}}}, 2 : i32) : !aie.objectfifo<{next_strip}>']
    if i: layout.append(f'    aie.objectfifo @values{i}({tile}, {{{tiles[i-1]}}}, 2 : i32) : !aie.objectfifo<{values}>')
  if cores>1:
    offsets = [i*_ROWS*kdim for i in range(cores)]
    layout += [f'    aie.objectfifo.link [@old] -> [{", ".join(old)}] ([] {offsets})',
               f'    aie.objectfifo.link [{", ".join(new[::2])}] -> [@next] ({offsets[::2]} [])']
  for i,tile in enumerate(tiles):
    dest = f'@values{i}' if i else '@coreout'
    strip_id = '            %i = arith.index_cast %s : index to i32' if cores==1 else f'''            %stride = arith.constant {cores} : index
            %lane = arith.constant {i} : index
            %first = arith.muli %s, %stride : index
            %index = arith.addi %first, %lane : index
            %i = arith.index_cast %index : index to i32'''
    # Merge the adjacent odd tile's updated state on each even tile. Four
    # independent state streams plus the readout exceed the four south links.
    merge = '' if cores==1 or i%2 else f'''
            %partner = aie.objectfifo.acquire {new[i+1]}(Consume, 1) : {next_strip}
            %width = arith.constant {_ROWS*kdim} : index
            scf.for %j = %zero to %width step %one {{
              %k = arith.addi %j, %width : index
              %a = memref.load %partner[%j] : {next_strip}
              memref.store %a, %n[%k] : {next_strip}
            }}
            aie.objectfifo.release {new[i+1]}(Consume, 1)'''
    # Neighboring tiles hand off their few output values in shared SRAM. The
    # head's readout leaves the column in natural order via one shim channel.
    gather = '' if i==cores-1 else f'''
            %in = aie.objectfifo.acquire @values{i+1}(Consume, 1) : {values}
            %tail = arith.constant {(cores-1-i)*_ROWS} : index
            %own = arith.constant {_ROWS} : index
            scf.for %j = %zero to %tail step %one {{
              %k = arith.addi %j, %own : index
              %a = memref.load %in[%j] : {values}
              memref.store %a, %y[%k] : {values}
            }}
            aie.objectfifo.release @values{i+1}(Consume, 1)'''
    layout.append(f'''    aie.core({tile}) {{
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %heads = arith.constant {heads} : index
      %strips = arith.constant {vdim//(_ROWS*cores)} : index
      %end = arith.constant 9223372036854775807 : index
      scf.for %call = %zero to %end step %one {{
        scf.for %h = %zero to %heads step %one {{
          %c = aie.objectfifo.acquire @controls(Consume, 1) : {ctrl}
          scf.for %s = %zero to %strips step %one {{
            %o = aie.objectfifo.acquire {old[i]}(Consume, 1) : {strip}
            %n = aie.objectfifo.acquire {new[i]}(Produce, 1) : {next_strip}
            %y = aie.objectfifo.acquire {dest}(Produce, 1) : {values}
{strip_id}
            func.call @delta_rows(%c, %o, %n, %y, %i) : ({ctrl}, {strip}, {next_strip}, {values}, i32) -> ()
            aie.objectfifo.release {old[i]}(Consume, 1){merge}
            aie.objectfifo.release {new[i]}(Produce, 1){gather}
            aie.objectfifo.release {dest}(Produce, 1)
          }}
          aie.objectfifo.release @controls(Consume, 1)
        }}
      }}
      aie.end
    }} {{stack_size = 8192 : i32}}''')
  program = '\n'.join(layout)
  return f'''module {{
  aie.device(npu2_1col) {{
    %shim = aie.tile(0, 0)
    func.func private @delta_rows({ctrl}, {strip}, {next_strip}, {values}, i32) attributes {{link_with = "kernel.o"}}
{program}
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
