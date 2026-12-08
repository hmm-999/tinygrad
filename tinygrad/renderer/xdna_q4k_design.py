"""One-column decode, sharding adjacent output row groups and preserving each row's K order."""

def q4k_core_count(n:int, k:int, cores:int|None=None) -> int:
  if type(n) is not int or type(k) is not int or k not in (2048,6144) or n%32 or not 32 <= n <= (6144 if k==2048 else 2048):
    raise ValueError("XDNA Q4_K GEMV supports K=2048 up to N=6144 or K=6144 up to N=2048, in groups of 32 outputs")
  if cores is None: return 4 if n%128 == 0 else 1
  if type(cores) is not int or cores not in (1,4) or n%(32*cores):
    raise ValueError("XDNA Q4_K GEMV requires one or four cores and equal groups of 32 rows per core")
  return cores

def q4k_design(n:int, k:int, cores:int|None=None) -> str:
  return packed_gemv_design(n,k,q4k_core_count(n,k,cores),4736,'q4k')

def packed_gemv_design(n:int, k:int, cores:int, tile_bytes:int, symbol:str) -> str:
  rows,chunks = n//(cores*32),k//256
  tile_words = tile_bytes//4
  a,b,c = f'memref<{k}xf32>',f'memref<{tile_words}xi32>','memref<32xf32>'
  weight_words = rows*cores*chunks*tile_words
  weights,result = f'memref<{weight_words}xi32>',f'memref<{n}xf32>'
  core_names = [f'%core{i}' for i in range(cores)]
  declarations = [f'    {core} = aie.tile(0, {2+i})' for i,core in enumerate(core_names)]
  # With K=6144 the 24 KiB activation spans two adjacent SRAM banks. Each core
  # keeps it for all its output rows, alongside separate ping-pong weight buffers.
  fifos = [f'    aie.objectfifo @activation(%shim, {{{", ".join(core_names)}}}, 1 : i32) : !aie.objectfifo<{a}>']
  if cores > 1:
    declarations.append('    %mem = aie.tile(0, 1)')
    fifos += [f'    aie.objectfifo @weights(%shim, {{%mem}}, 2 : i32) : !aie.objectfifo<memref<{cores*tile_words}xi32>>',
              f'    aie.objectfifo @result(%mem, {{%shim}}, 2 : i32) : !aie.objectfifo<memref<{cores*32}xf32>>']
  core_loops = []
  for lane,core in enumerate(core_names):
    incoming,outgoing = (f'@weights{lane}',f'@result{lane}') if cores > 1 else ('@weights','@result')
    peer = '%mem' if cores > 1 else '%shim'
    fifos += [f'    aie.objectfifo {incoming}({peer}, {{{core}}}, 2 : i32) : !aie.objectfifo<{b}>',
              f'    aie.objectfifo {outgoing}({core}, {{{peer}}}, 1 : i32) : !aie.objectfifo<{c}>']
    core_loops.append(f'''    aie.core({core}) {{
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %rows = arith.constant {rows} : index
      %chunks = arith.constant {chunks} : index
      %end = arith.constant 9223372036854775807 : index
      scf.for %call = %zero to %end step %one {{
        %a = aie.objectfifo.acquire @activation(Consume, 1) : {a}
        scf.for %row = %zero to %rows step %one {{
          %c = aie.objectfifo.acquire {outgoing}(Produce, 1) : {c}
          func.call @{symbol}_reset(%c) : ({c}) -> ()
          scf.for %chunk = %zero to %chunks step %one {{
            %q = arith.index_cast %chunk : index to i32
            %b = aie.objectfifo.acquire {incoming}(Consume, 1) : {b}
            func.call @{symbol}_accumulate(%a, %b, %c, %q) : ({a}, {b}, {c}, i32) -> ()
            aie.objectfifo.release {incoming}(Consume, 1)
          }}
          aie.objectfifo.release {outgoing}(Produce, 1)
        }}
        aie.objectfifo.release @activation(Consume, 1)
      }}
      aie.end
    }} {{stack_size = 8192 : i32}}''')
  if cores > 1:
    # Each memory-tile weight object contains one K tile for each participating core.
    ins = ', '.join(f'@weights{i}' for i in range(cores))
    outs = ', '.join(f'@result{i}' for i in range(cores))
    fifos += [f'    aie.objectfifo.link [@weights] -> [{ins}] ([] {[i*tile_words for i in range(cores)]})',
              f'    aie.objectfifo.link [{outs}] -> [@result] ({[i*32 for i in range(cores)]} [])']
    # The shim's inner strided dimension is limited to 1,023 words. Q4_K uses
    # two groups of 592 words and Q8_0 uses four groups of 544 contiguous words.
    width = tile_words
    while width > 1023:
      if width%2: raise ValueError('packed XDNA weight tile needs equal DMA segments')
      width //= 2
    w_sizes = f'[{chunks},{cores},{tile_words//width},{width}][{tile_words},{chunks*tile_words},{width},1]'
    weight_dma = '\n'.join(
      f'      aiex.npu.dma_memcpy_nd(%w[0,0,0,{row*cores*chunks*tile_words}]{w_sizes}) '
      f'{{metadata = @weights, id = 1 : i64, issue_token = true}} : {weights}\n      aiex.npu.dma_wait {{symbol = @weights}}'
      for row in range(rows))
  else:
    weight_dma = f'      aiex.npu.dma_memcpy_nd(%w[0,0,0,0][1,1,1,{weight_words}][0,0,0,1]) {{metadata = @weights, id = 1 : i64}} : {weights}'
  layout = '\n'.join(declarations+fifos+core_loops)
  return f'''module {{
  aie.device(npu2_1col) {{
    %shim = aie.tile(0, 0)
    func.func private @{symbol}_reset({c}) attributes {{link_with = "kernel.o"}}
    func.func private @{symbol}_accumulate({a}, {b}, {c}, i32) attributes {{link_with = "kernel.o"}}
{layout}
    aie.runtime_sequence(%a : {a}, %w : {weights}, %c : {result}) {{
      aiex.npu.dma_memcpy_nd(%c[0,0,0,0][1,1,1,{n}][0,0,0,1]) {{metadata = @result, id = 2 : i64}} : {result}
      aiex.npu.dma_memcpy_nd(%a[0,0,0,0][1,1,1,{k}][0,0,0,1]) {{metadata = @activation, id = 0 : i64}} : {a}
{weight_dma}
      aiex.npu.dma_wait {{symbol = @result}}
    }}
  }}
}}'''
