"""A single-column BF16 GEMM with three directly addressed argument buffers."""
import json
from tinygrad.renderer.xdna_gemm import DIRECT_GEMM_COLS, direct_gemm_eligible, BF16_SAFE_MIN, BF16_SAFE_MAX, bf16_gemm_preamble, bf16_vector_row

TN = DIRECT_GEMM_COLS

def render_direct_gemm(meta:dict) -> str:
  if not direct_gemm_eligible(meta): raise ValueError('unsupported direct XDNA GEMM layout')
  m,_,k = meta['gemm']['shape']
  tk = meta['gemm'].get('tile_k',64)
  lower,upper = hex(BF16_SAFE_MIN),hex(BF16_SAFE_MAX)
  # The memory tile transposes 32-bit words. Deinterleave their two BF16
  # elements on the core before consuming the shared ordered reduction.
  source = bf16_gemm_preamble(TN,k,True)+f'''extern "C" void direct_reset(float *c) {{
  for (int i=0; i<{m*TN}; i++) c[i] = 0.0f;
}}
static inline void direct_step(const unsigned short *a, v32int16 weights, float *accumulator, unsigned int k) {{
  v32int16 magnitude = weights & (v32int16)broadcast_to_v32int16((short)0x7fff);
  bool safe_b = !(lt(magnitude,broadcast_to_v32int16((short){lower})) | lt(broadcast_to_v32int16((short){upper}),magnitude));
  for (unsigned int m=0; m<{m}; m++) {{
    if (safe_b && tg_bf16_operand_ok(a[m*{k}+k])) {{
      v32bfloat16 bv = (v32bfloat16)weights;
      {bf16_vector_row(TN,k)}
    }} else {{
      unsigned short words[{TN}] __attribute__((aligned(64)));
      *(v32int16*)words = weights;
      for (unsigned int n=0; n<{TN}; n++) accumulator[m*{TN}+n] += tg_bf16(a[m*{k}+k])*tg_bf16(words[n]);
    }}
  }}
}}
extern "C" void direct_dot(const unsigned short *activation, const v32int16 *pairs, float *accumulator, unsigned int chunk) {{
  const unsigned short *a = activation + chunk*{tk};
  for (unsigned int i=0; i<{tk//2}; i++) {{
    v32int16 lo = pairs[2*i], hi = pairs[2*i+1];
    direct_step(a,(v32int16)shuffle(lo,hi,T16_32x2_lo),accumulator,2*i);
    direct_step(a,(v32int16)shuffle(lo,hi,T16_32x2_hi),accumulator,2*i+1);
  }}
}}
'''
  g = {key:value for key,value in meta['gemm'].items() if key != 'compute_tiles'}
  # Cache identity includes both halves of the executable, including the DMA routing.
  return json.dumps({**meta,'gemm':g,'direct_gemm':True,'source':source,'design':direct_gemm_design(meta)},sort_keys=True)

def direct_gemm_design(meta:dict) -> str:
  if not direct_gemm_eligible(meta): raise ValueError('unsupported direct XDNA GEMM layout')
  m,n,k = meta['gemm']['shape']
  tk = meta['gemm'].get('tile_k',64)
  a = f'memref<{m*k//2}xi32>'
  b = f'memref<{TN*tk//2}xi32>'
  c = f'memref<{m*TN}xf32>'
  full_b,full_c = f'memref<{n*k//2}xi32>',f'memref<{m*n}xf32>'
  # The shim's outer BD iteration field is six bits (encoded as count-1).
  # Drain the result for each band before reusing its weight and result descriptors.
  transfers = []
  for first in range(0,n,64*TN):
    count = min((n-first)//TN,64)
    transfers.append(f'''      aiex.npu.dma_memcpy_nd(%c[0,0,0,{first}][1,{count},{m},{TN}][0,{TN},{n},1])
        {{metadata = @result, id = 2 : i64}} : {full_c}''')
    if first == 0:
      transfers.append(f'''      aiex.npu.dma_memcpy_nd(%a[0,0,0,0][1,1,1,{m*k//2}][0,0,0,1]) {{metadata = @activation, id = 0 : i64}} : {a}''')
    transfers.append(f'''      aiex.npu.dma_memcpy_nd(%b[0,0,0,{first*k//2}][{count},{k//tk},{TN},{tk//2}][{TN*k//2},{tk//2},{k//2},1])
        {{metadata = @weights, id = 1 : i64}} : {full_b}
      aiex.npu.dma_wait {{symbol = @result}}''')
  dma = '\n'.join(transfers)
  return f'''module {{
  aie.device(npu2_1col) {{
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %core = aie.tile(0, 2)
    func.func private @direct_reset({c}) attributes {{link_with = "kernel.o"}}
    func.func private @direct_dot({a}, {b}, {c}, i32) attributes {{link_with = "kernel.o"}}
    aie.objectfifo @activation(%shim, {{%core}}, 1 : i32) : !aie.objectfifo<{a}>
    aie.objectfifo @weights(%shim, {{%mem}}, 2 : i32) : !aie.objectfifo<{b}>
    aie.objectfifo @pairs(%mem dimensionsToStream [<size = {tk//2}, stride = 1>, <size = {TN}, stride = {tk//2}>],
      {{%core}}, 1 : i32) : !aie.objectfifo<{b}>
    aie.objectfifo.link [@weights] -> [@pairs] ([] [])
    aie.objectfifo @result(%core, {{%shim}}, 1 : i32) : !aie.objectfifo<{c}>
    aie.core(%core) {{
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %columns = arith.constant {n//TN} : index
      %chunks = arith.constant {k//tk} : index
      %end = arith.constant 9223372036854775807 : index
      scf.for %call = %c0 to %end step %c1 {{
        %a = aie.objectfifo.acquire @activation(Consume, 1) : {a}
        scf.for %col = %c0 to %columns step %c1 {{
          %c = aie.objectfifo.acquire @result(Produce, 1) : {c}
          func.call @direct_reset(%c) : ({c}) -> ()
          scf.for %q = %c0 to %chunks step %c1 {{
            %chunk = arith.index_cast %q : index to i32
            %b = aie.objectfifo.acquire @pairs(Consume, 1) : {b}
            func.call @direct_dot(%a, %b, %c, %chunk) : ({a}, {b}, {c}, i32) -> ()
            aie.objectfifo.release @pairs(Consume, 1)
          }}
          aie.objectfifo.release @result(Produce, 1)
        }}
        aie.objectfifo.release @activation(Consume, 1)
      }}
      aie.end
    }} {{stack_size = 8192 : i32}}
    aie.runtime_sequence(%a : {a}, %b : {full_b}, %c : {full_c}) {{
{dma}
    }}
  }}
}}'''
