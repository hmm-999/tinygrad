from __future__ import annotations
import hashlib, json, os, pathlib, struct, subprocess, tempfile
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ContextVar, Target, XDNA_DIRECT_GEMM, round_up
from tinygrad.renderer import Compiler, CompileError
from tinygrad.renderer.cstyle import ClangRenderer, create_non_native_float_pats, pm_bf16_ushort_const, pm_narrow_uint
from tinygrad.renderer.xdna_gemm import direct_gemm_eligible, MAX_GEMM_BATCH, match_gemm, render_gemm, render_fp32_gemm
from tinygrad.renderer.xdna_matvec import match_matvec
from tinygrad.renderer.xdna_direct import render_direct_gemm
from tinygrad.renderer.xdna_gather import match_gather, render_gather
from tinygrad.renderer.xdna_pointwise import match_pointwise, validate_pointwise
from tinygrad.renderer.xdna_window import affine_batch_window, difference_bounds, normalize_index, row_address, window_plan
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher

# Conservative starting point: two single-buffer FIFOs plus stack in tile SRAM.
MAX_PACKET_BYTES = 16384
XDNA_MATVEC = ContextVar('XDNA_MATVEC',1)

def affine_stride(idx:UOp, r:UOp) -> int:
  if idx is r: return 1
  # Nested ranges carry AFTER dependencies on outer loops for scheduling. Their
  # values remain independent when only the scheduling dependency mentions r.
  if idx.op is Ops.RANGE and r not in idx.src[0].without_after.backward_slice: return 0
  if idx.op is Ops.AFTER: return affine_stride(idx.src[0], r)
  if r not in idx.backward_slice: return 0
  if idx.op in (Ops.ADD, Ops.SUB):
    return affine_stride(idx.src[0], r) + (1 if idx.op is Ops.ADD else -1)*affine_stride(idx.src[1], r)
  if idx.op is Ops.NEG: return -affine_stride(idx.src[0], r)
  if idx.op is Ops.CAST and idx.dtype.min <= idx.src[0].vmin <= idx.src[0].vmax <= idx.dtype.max:
    return affine_stride(idx.src[0], r)
  if idx.op is Ops.MUL:
    for a,b in (idx.src, idx.src[::-1]):
      if b.vmin == b.vmax: return affine_stride(a, r)*int(b.vmin)
  if idx.op is Ops.SHL and idx.src[1].vmin == idx.src[1].vmax:
    return affine_stride(idx.src[0], r)*(1 << int(idx.src[1].vmin))
  raise NotImplementedError("XDNA tiling requires affine indices")

def affine_tiles(uops:list[UOp]) -> tuple[UOp, int, int, dict[UOp, tuple[int, int, int]]]:
  """Bound argument windows for independent outer-loop iterations. Units are bytes.

  A contiguous envelope may include unused elements; copying those in preserves
  masked stores. Non-affine accesses retain their whole bounded window. Reject
  loop-carried state rather than guessing that a reduction can be split.
  """
  fail = "XDNA kernel needs DMA tiling beyond the supported independent affine outer loop"
  if not (ranges:=[u for u in uops if u.op is Ops.RANGE]): raise NotImplementedError(fail)
  r = ranges[0]
  if r.dtype != dtypes.int32 or r.src[0].vmin != r.src[0].vmax: raise NotImplementedError(fail)
  trips = int(r.src[0].vmax)
  if not 0 < trips < 2**31: raise NotImplementedError(fail)
  active, entered = False, False
  controls:list[UOp] = []
  outer_buffers:set[UOp] = set()
  initialized:set[UOp] = set()
  for u in uops:
    if u.op is Ops.CALL: raise NotImplementedError(fail)
    if u.op is Ops.INDEX and u.addrspace == AddrSpace.GLOBAL and u.src[0].op is not Ops.PARAM: raise NotImplementedError(fail)
    if u.op in (Ops.RANGE, Ops.IF): controls.append(u)
    if u.op in (Ops.END, Ops.ENDIF): controls.pop()
    if u is r: active, entered = True, True
    if u.op is Ops.END and r in u.src[1:]: active = False
    if u.op is Ops.BACKEDGE: raise NotImplementedError(fail)
    if u.op is Ops.BUFFER and not entered: outer_buffers.add(u)
    if u.op in (Ops.LOAD, Ops.STORE) and (buf:=u.src[0].buf_uop) in outer_buffers:
      # A scalar accumulator declared outside the loop is safe only when every
      # iteration initializes it unconditionally before any read. Positive-trip
      # nested loops also guarantee initialization; conditional/empty ones don't.
      if (u.op is Ops.STORE and active and all(c.op is Ops.RANGE and c.src[0].vmin > 0 for c in controls) and
          buf.max_numel() == 1 and u.src[0].dtype == buf.dtype and
          u.src[0].op is Ops.INDEX and u.src[0].src[1].vmin == u.src[0].src[1].vmax == 0): initialized.add(buf)
      if buf not in initialized: raise NotImplementedError(fail)
    if u.op is Ops.STORE and not active: raise NotImplementedError(fail)
    if entered and not active and u.op in (Ops.RANGE, Ops.IF): raise NotImplementedError(fail)
  windows = {}
  for p in (u for u in uops if u.op is Ops.PARAM):
    full = p.max_numel()*p.dtype.itemsize
    accesses = [u for u in uops if u.op is Ops.INDEX and u.src[0] is p]
    if p.addrspace == AddrSpace.ALU or not accesses:
      windows[p] = (0, 0, full)
      continue
    bounds = []
    try:
      for a in accesses:
        idx = a.src[1]
        stride = affine_stride(idx, r)
        if stride < 0: raise NotImplementedError(fail)
        at_zero = idx.substitute({r:r.const_like(0)}).simplify()
        bounds.append((stride, int(at_zero.vmin), int(at_zero.vmax)+a.max_numel()))
    except NotImplementedError:
      # A bounded non-affine view (e.g. shared GQA heads) can retain its entire
      # access window while other arguments stream. Never guess its stride.
      bounds = [(0,int(a.src[1].vmin),int(a.src[1].vmax)+a.max_numel()) for a in accesses]
    if len({b[0] for b in bounds}) != 1: raise NotImplementedError(fail)
    stride, base, end = bounds[0][0], min(b[1] for b in bounds), max(b[2] for b in bounds)
    windows[p] = (base*p.dtype.itemsize, stride*p.dtype.itemsize, (end-base)*p.dtype.itemsize)
  def packet_size(count): return 64 + sum(round_up(span+stride*(count-1), 64) for _,stride,span in windows.values())
  if packet_size(1) > MAX_PACKET_BYTES: raise NotImplementedError(fail)
  lo, hi = 1, trips
  while lo < hi:
    mid = (lo+hi+1)//2
    if packet_size(mid) <= MAX_PACKET_BYTES: lo = mid
    else: hi = mid-1
  return r, trips, lo, windows

def tile_program(size:int, batch:int=1, output_size:int|None=None, compute_tiles:int=1) -> str:
  if output_size is None: output_size = size
  if any(type(s) is not int or not 0 < s <= MAX_PACKET_BYTES or s % 64 for s in (size,output_size)):
    raise ValueError("invalid XDNA packet size")
  if type(batch) is not int or not 1 <= batch <= MAX_GEMM_BATCH: raise ValueError("invalid XDNA packet batch")
  in_ty,out_ty = f'memref<{size}xi8>',f'memref<{output_size}xi8>'
  in_batch_ty,out_batch_ty = f'memref<{size*batch}xi8>',f'memref<{output_size*batch}xi8>'
  if type(compute_tiles) is not int or compute_tiles not in (1,2) or batch%compute_tiles:
    raise ValueError("invalid XDNA compute tile count for batch")
  per_tile = batch//compute_tiles
  cores,transfers,waits = [],[],[]
  # Preserve the original single-tile input descriptor. An output completion
  # on each tile implies that the tile has consumed its input.
  input_token = ', issue_token = true' if compute_tiles == 1 else ''
  for lane in range(compute_tiles):
    cores.append(f'''    %tile{lane} = aie.tile(0, {2+lane})
    aie.objectfifo @input{lane}(%shim, {{%tile{lane}}}, 1 : i32) : !aie.objectfifo<{in_ty}>
    aie.objectfifo @output{lane}(%tile{lane}, {{%shim}}, 1 : i32) : !aie.objectfifo<{out_ty}>
    aie.core(%tile{lane}) {{
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %end = arith.constant 9223372036854775807 : index
      scf.for %iteration = %c0 to %end step %c1 {{
        %in = aie.objectfifo.acquire @input{lane}(Consume, 1) : {in_ty}
        %out = aie.objectfifo.acquire @output{lane}(Produce, 1) : {out_ty}
        func.call @tinygrad_kernel(%in, %out) : ({in_ty}, {out_ty}) -> ()
        aie.objectfifo.release @input{lane}(Consume, 1)
        aie.objectfifo.release @output{lane}(Produce, 1)
      }}
      aie.end
    }} {{stack_size = 8192 : i32}}''')
    transfers.append(f'''      aiex.npu.dma_memcpy_nd(%out[0,0,0,{lane*per_tile*output_size}][1,1,1,{per_tile*output_size}][0,0,0,1])
        {{metadata = @output{lane}, id = {2*lane+1} : i64}} : {out_batch_ty}
      aiex.npu.dma_memcpy_nd(%in[0,0,0,{lane*per_tile*size}][1,1,1,{per_tile*size}][0,0,0,1])
        {{metadata = @input{lane}, id = {2*lane} : i64{input_token}}} : {in_batch_ty}''')
    waits.append(f'      aiex.npu.dma_wait {{symbol = @output{lane}}}')
  core_program,dma_program = '\n'.join(cores),'\n'.join(transfers+waits)
  return f'''module {{
  aie.device(npu2_1col) {{
    %shim = aie.tile(0, 0)
    func.func private @tinygrad_kernel({in_ty}, {out_ty}) attributes {{link_with = "kernel.o"}}
{core_program}
    aie.runtime_sequence(%in : {in_batch_ty}, %out : {out_batch_ty}) {{
{dma_program}
    }}
  }}
}}'''

class XDNACompiler(Compiler):
  def __init__(self):
    self.peano, self.aiecc = os.environ.get('XDNA_PEANO', ''), os.environ.get('XDNA_AIECC', '')
    if not self.peano or not self.aiecc: raise RuntimeError("XDNA compilation needs XDNA_PEANO and XDNA_AIECC; enter the Nix dev shell")
    fingerprint = hashlib.sha256((self.peano+'\0'+self.aiecc).encode()).hexdigest()[:16]
    super().__init__(f'compile_xdna_v9_{fingerprint}')

  def compile(self, src:str) -> bytes:
    spec = json.loads(src)
    with tempfile.TemporaryDirectory(prefix='tinygrad-xdna-') as tmp:
      root = pathlib.Path(tmp)
      cxx = 'q4k_gemv' in spec or 'q8_gemv' in spec or spec.get('gemm',{}).get('input_dtype') == 'bfloat16'
      filename = 'kernel.cpp' if cxx else 'kernel.c'
      (root/filename).write_text(spec['source'])
      layout = spec.get('gemm',spec.get('window',{}))
      if 'pointwise' in spec:
        validate_pointwise({k:v for k,v in spec.items() if k!='source'})
        g,ps = spec['pointwise'],spec['params']
        inp,out = (ps[i]['itemsize'] for i in g['roles'])
        design = tile_program(g['chunk']*inp,g['trips']//g['chunk'],g['chunk']*out,g['compute_tiles'])
      else:
        design = spec.pop('design') if 'design' in spec else \
          tile_program(spec['size'],spec.get('batch',1),spec.get('output_size'),layout.get('compute_tiles',1))
      (root/'design.mlir').write_text(design)
      commands = [
        [self.peano+'/bin/'+('clang++' if cxx else 'clang'), '--target=aie2p-none-unknown-elf', '-O2', '-c', '-ffreestanding', '-fno-builtin',
         '-fno-math-errno', '-fno-unroll-loops', '-fwrapv', '-ffp-contract=off', '-fstack-usage', '-Werror', filename, '-o', 'kernel.o'],
        [self.aiecc, 'design.mlir', '--peano='+self.peano, '--get-pdi', '--get-npu-insts', '--pdi-name=kernel.pdi',
         '--npu-insts-name=insts.bin', '--output-dir='+tmp],
      ]
      for cmd in commands:
        try: subprocess.run(cmd, cwd=tmp, check=True, capture_output=True, timeout=180)
        except subprocess.CalledProcessError as e:
          raise CompileError(f"XDNA {pathlib.Path(cmd[0]).name}:\n{e.stdout.decode(errors='replace')}\n{e.stderr.decode(errors='replace')}") from e
        except subprocess.TimeoutExpired as e: raise CompileError(f"XDNA {pathlib.Path(cmd[0]).name} exceeded the 180s compile timeout") from e
        if cmd is commands[0]:
          # Reserve 1 KiB for the MLIR loop and compiler support routines. Summing
          # all generated frames conservatively bounds our non-recursive C code.
          frames = [line.split('\t') for line in (root/'kernel.su').read_text().splitlines()]
          if any(f[-1] != 'static' for f in frames) or sum(int(f[-2]) for f in frames) > 7168:
            raise CompileError("XDNA kernel exceeds the tile's 8 KiB stack reservation")
      meta = json.dumps({k:v for k,v in spec.items() if k != 'source'}).encode()
      pdi, insts = (root/'kernel.pdi').read_bytes(), (root/'insts.bin').read_bytes()
      return b'XDNA\x01' + struct.pack('<III', len(meta), len(pdi), len(insts)) + meta + pdi + insts

class XDNARenderer(ClangRenderer):
  pointwise:tuple[UOp,dict]|None = None
  packed_args = False
  supports_float4 = False
  has_shared = False
  buffer_suffix = ''
  code_for_op = {**{k:v for k,v in ClangRenderer.code_for_op.items() if k is not Ops.SQRT}, Ops.TRUNC:lambda x,dtype:f'tg_truncf({x})'}
  type_map = {**ClangRenderer.type_map, dtypes.int64:'long long', dtypes.uint64:'unsigned long long', dtypes.bfloat16:'unsigned short'}
  # Keep BF16 storage and casts visible for typed GEMM matching. Generic BF16
  # arithmetic still widens to FP32 and explicitly rounds its result to BF16.
  extra_matcher = pm_narrow_uint + create_non_native_float_pats((dtypes.bfloat16,))
  string_rewrite = pm_bf16_ushort_const + PatternMatcher([
    (UPat(Ops.RANGE, name='x'), lambda ctx,x:ctx.render_range(x)),
    (UPat((Ops.CMPEQ,Ops.CMPNE),src=(UPat.var('a',dtypes.float32),UPat.var('a')),name='x'), lambda ctx,x,a:
     f'((tg_fbits({ctx[a]})&0x7fffffffu){">" if x.op is Ops.CMPNE else "<="}0x7f800000u)' if x.max_numel()==1 else None),
    (UPat((Ops.CMPEQ,Ops.CMPNE),src=[UPat.var('a',dtypes.float32),UPat.cvar('c').cast(dtypes.float32)],name='x'), lambda ctx,x,a,c:
     f'(tg_fbits({ctx[a]}){"!=" if x.op is Ops.CMPNE else "=="}{hex(0x7f800000 if c.val>0 else 0xff800000)}u)'
     if x.max_numel()==1 and abs(c.val)==float('inf') else None),
  ]) + ClangRenderer.string_rewrite

  def __init__(self, target:Target): self.target, self.compiler = target, XDNACompiler()
  def supported_dtypes(self): return {dtypes.bool, dtypes.int8, dtypes.uint8, dtypes.int16, dtypes.uint16,
                                     dtypes.int32, dtypes.uint32, dtypes.int64, dtypes.uint64, dtypes.float32, dtypes.bfloat16}

  def render_cast(self, u:UOp, val:str) -> str:
    if dtypes.bfloat16 in (u.dtype,u.src[0].dtype):
      if (u.src[0].dtype,u.dtype) not in ((dtypes.bfloat16,dtypes.float32),(dtypes.float32,dtypes.bfloat16)):
        raise NotImplementedError('XDNA BF16 casts require a float32 intermediate')
      function = 'tg_bf16_to_float' if u.src[0].dtype == dtypes.bfloat16 else 'tg_float_to_bf16'
      if u.max_numel() == 1: return f'{function}({val})'
      return f'({self.render_type(u)}){{' + ','.join(f'{function}(({val})[{i}])' for i in range(u.max_numel())) + '}'
    if u.dtype in (dtypes.int64, dtypes.uint64) and u.src[0].dtype == dtypes.float32:
      if u.max_numel() == 1: return f'({self.render_type(u)})tg_ftoi64({val})'
      return f'({self.render_type(u)}){{' + ','.join(f'tg_ftoi64(({val})[{i}])' for i in range(u.max_numel())) + '}'
    return super().render_cast(u, val)

  def render(self, uops:list[UOp]) -> str:
    if any(u.dtype == dtypes.float64 for u in uops): raise NotImplementedError("XDNA float64 arithmetic is unsupported")
    total = sum(round_up(u.max_numel()*u.dtype.itemsize, 64) for u in uops if u.op is Ops.PARAM)
    if total > MAX_PACKET_BYTES and (gather:=match_gather(uops)) is not None: return render_gather(gather)
    if (total > MAX_PACKET_BYTES or any(u.op is Ops.PARAM and u.dtype == dtypes.bfloat16 for u in uops)) and \
        (gemm:=match_gemm(uops)) is not None:
      if XDNA_DIRECT_GEMM and direct_gemm_eligible(gemm): return render_direct_gemm(gemm)
      return render_gemm(gemm)
    if XDNA_MATVEC and total > MAX_PACKET_BYTES and (mv:=match_matvec(uops)) is not None:
      return render_fp32_gemm(mv,(1,*mv['matvec']['shape'][1:]))
    self.tiling, self.windowing = None, None
    self.pointwise = match_pointwise(uops) if total>MAX_PACKET_BYTES else None
    if self.pointwise: return super().render(uops)
    if total > MAX_PACKET_BYTES:
      try: self.tiling = affine_tiles(uops)
      except NotImplementedError: self.windowing = window_plan(uops)
      else:
        self.windowing = affine_batch_window(uops,self.tiling)
        if self.windowing: self.tiling = None
    return super().render(uops)

  def render_range(self, x:UOp):
    if self.pointwise and x is self.pointwise[0]:
      return f"for (int {self[x]} = 0; {self[x]} < {self.pointwise[1]['pointwise']['chunk']}; {self[x]}++) {{"
    if self.windowing and x in self.windowing[0]:
      i,n = self.windowing[0].index(x),len(self.windowing[0])
      return f'for (int {self[x]} = tg_window[{i}]; {self[x]} < tg_window[{n+i}]; {self[x]}++) {{'
    if self.tiling and x is self.tiling[0]: return f'for (int {self[x]} = tg_start; {self[x]} < tg_end; {self[x]}++) {{'
    return None

  def render_index(self, x:UOp, buf:UOp, idx:UOp):
    if self.pointwise: return f'({self[buf]}+{self[self.pointwise[0]]})'
    if self.windowing and buf in self.windowing[1] and buf.addrspace != AddrSpace.ALU:
      p = self.windowing[1].index(buf)
      param = self.windowing[2]['params'][p]
      if planes:=param.get('planes'):
        lane, = self.windowing[0]
        base,_ = difference_bounds(normalize_index(idx),lane)
        offset = planes.index(base)*self.windowing[2]['window']['chunk']
        return f'({self[buf]}+({offset}+({self[lane]}-tg_window[0])))'
      if segments:=param.get('segments'):
        row,lane = self.windowing[0]
        _,bias = row_address(normalize_index(idx),row,lane)
        offset = 0
        for b,lo,hi in segments:
          if b==bias: return f'({self[buf]}+({self[lane]}+({offset-lo})))'
          offset += hi-lo
        raise ValueError('missing XDNA row segment for source index')
      i,step = 2*len(self.windowing[0])+p,param['step']
      return f'({self[buf]}+((({self[idx]})-tg_window[{i}])/{step}))'
    if self.tiling and buf in self.tiling[3]:
      base, stride, _ = self.tiling[3][buf]
      return f'({self[buf]}+(({self[idx]})-({base//buf.dtype.itemsize}+{stride//buf.dtype.itemsize}*tg_start)))'
    return super().render_index(x, buf, idx)

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    source = super().render_kernel(function_name, kernel, bufs, uops, prefix)
    # Peano's legalizer cannot lower G_IS_FPCLASS for combined NaN/Inf checks.
    # Volatile keeps InstCombine from turning the integer comparisons back into FP classification.
    if 'tg_fbits(' in source:
      source = '''static inline unsigned tg_fbits(float x) {
  volatile unsigned bits = __builtin_bit_cast(unsigned, x);
  return bits;
}
'''+source
    if any(u.dtype == dtypes.bfloat16 for u in uops):
      # Match Clang's manual BF16 conversions: widening preserves all storage
      # bits, narrowing uses ties-to-even and retains NaN payload information.
      source = '''static inline float tg_bf16_to_float(unsigned short x) {
  union { unsigned int u; float f; } v = {.u=(unsigned int)x << 16};
  return v.f;
}
static inline unsigned short tg_float_to_bf16(float x) {
  union { float f; unsigned int u; } v = {.f=x};
  if ((0u-v.u) & 0x7f800000u) v.u += ((v.u >> 16) & 1u)+0x7fffu;
  else if (v.u & 0xffffu) v.u |= 0x10000u;
  return (unsigned short)(v.u >> 16);
}
'''+source
    if any(u.op is Ops.CAST and u.dtype in (dtypes.int64,dtypes.uint64) and u.src[0].dtype == dtypes.float32 for u in uops):
      # The target's compiler-rt has integer arithmetic and integer-to-float
      # conversions, but no __fix[uns]sfdi. Use the IEEE significand/exponent.
      # As with C casts, only finite values representable by the result dtype
      # have a specified numeric result; guard other inputs against shift UB.
      source = '''static inline unsigned long long tg_ftoi64(float x) {
  union { float f; unsigned int u; } v = {.f=x};
  int exponent = (int)((v.u >> 23) & 255)-127;
  if (exponent < 0 || exponent > 63) return 0;
  unsigned long long significand = (v.u & 0x7fffffu) | 0x800000u;
  unsigned long long magnitude = exponent >= 23 ? significand << (exponent-23) : significand >> (23-exponent);
  return v.u >> 31 ? -magnitude : magnitude;
}
'''+source
    # Peano has no scalar llvm.trunc.f32 lowering. Clear the fractional mantissa
    # bits directly, preserving signed zero, infinities and NaNs.
    if any(u.op is Ops.TRUNC for u in uops):
      source = '''static inline float tg_truncf(float x) {
  union { float f; unsigned int u; } v = {.f=x};
  unsigned int exponent = (v.u >> 23) & 255;
  if (exponent < 127) v.u &= 0x80000000u;
  else if (exponent < 150) v.u &= ~((1u << (150-exponent))-1u);
  return v.f;
}
'''+source
    if self.pointwise:
      _,meta = self.pointwise
      roles = meta['pointwise']['roles']
      args = [f"({self.render_dtype(u.dtype)}*){'in' if u.arg.slot==roles[0] else 'out'}" for _,(u,_) in bufs]
      source += f"\nvoid tinygrad_kernel(const unsigned char *in, unsigned char *out) {{ {function_name}({', '.join(args)}); }}\n"
      return json.dumps({**meta,'source':source},sort_keys=True)
    if self.windowing:
      axes,params,meta = self.windowing
      count = 2*len(axes)+len(params)
      # The C signature follows declaration order. DMA metadata follows TinyELF slot order.
      call_args = []
      for _,(u,_) in bufs:
        p = meta['params'][params.index(u)]
        cast = f'({self.render_dtype(u.dtype)}*)(out+{p["offset"]})'
        call_args.append(f'*({cast})' if p['scalar'] else cast)
      source = f'static int tg_window[{count}];\n'+source
      source += f'''\nvoid tinygrad_kernel(const unsigned char *in, unsigned char *out) {{
  for (unsigned int i=0; i<{count}; i++) tg_window[i]=((const int*)in)[i];
  for (unsigned int i=0; i<{meta['size']}; i++) out[i]=in[i];
  if (!((const unsigned int*)in)[{count}]) return;
  {function_name}({', '.join(call_args)});
}}\n'''
      return json.dumps({**meta,'source':source},sort_keys=True)
    offset, params, call_args = (64 if self.tiling else 0), [], []
    for _, (param, mutable) in bufs:
      scalar = param.addrspace == AddrSpace.ALU
      size = param.dtype.itemsize if scalar else param.max_numel()*param.dtype.itemsize
      if not isinstance(size, int): raise NotImplementedError("XDNA requires bounded buffer sizes")
      full_size, base, stride = size, 0, 0
      if self.tiling:
        base, stride, span = self.tiling[3][param]
        size = span+stride*(self.tiling[2]-1)
      offset = round_up(offset, 64)
      params.append({'offset':offset, 'size':size, 'scalar':scalar, 'write':mutable and not scalar,
                     'buffer_size':full_size, 'base':base, 'stride':stride})
      cast = f'({self.render_dtype(param.dtype)}*)(out+{offset})'
      call_args.append(f'*({cast})' if scalar else cast)
      offset += size
    size = max(64, round_up(offset, 64))
    if size > MAX_PACKET_BYTES:
      raise NotImplementedError(f"XDNA kernel exceeds the {MAX_PACKET_BYTES} byte packet limit")
    if self.tiling: source = 'static int tg_start, tg_end;\n'+source
    setup = 'tg_start = ((const int*)in)[0]; tg_end = ((const int*)in)[1];' if self.tiling else ''
    source += f'''\nvoid tinygrad_kernel(const unsigned char *in, unsigned char *out) {{
  {setup}
  for (unsigned int i=0; i<{size}; i++) out[i]=in[i];
  {function_name}({', '.join(call_args)});
}}\n'''
    return json.dumps({'source':source, 'size':size, 'params':params,
                       'tiles':list(self.tiling[1:3]) if self.tiling else [1, 1], 'tiled':self.tiling is not None}, sort_keys=True)
