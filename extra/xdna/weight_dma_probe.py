"""Read two BF16 weight tiles from one raw XDNA buffer with strided DMA.

In the Nix shell, run `python -m extra.xdna.weight_dma_probe --run`.
Without --run the probe only compiles. Each shim descriptor addresses pairs
of BF16 values as i32 words. The core XORs each word with a runtime tag.
"""
import argparse, hashlib, pathlib, random, struct, subprocess, tempfile
from tinygrad.renderer.xdna import XDNACompiler
from tinygrad.runtime.support.xdna import XDNA

N,K = 64,576
COLS,DEPTH = 32,192
BLOCKS = ((0,0),(32,384))
WORDS = COLS*DEPTH//2
GUARD = 16  # 32-bit words before and after each output, and on both sides of B
B_WORDS = 2*GUARD+N*K//2
C_WORDS = len(BLOCKS)*(WORDS+GUARD)+GUARD

def design() -> str:
  tile = f'memref<{WORDS}xi32>'
  weight_buf = f'memref<{B_WORDS}xi32>'
  output_buf = f'memref<{C_WORDS}xi32>'
  transfers = []
  for i,(col,k) in enumerate(BLOCKS):
    start = GUARD+(col*K+k)//2
    transfers.append(f'''      aiex.npu.dma_memcpy_nd(%c[0,0,0,{GUARD+i*(WORDS+GUARD)}][1,1,1,{WORDS}][0,0,0,1])
        {{metadata = @output, id = {3*i+2} : i64}} : {output_buf}
      aiex.npu.dma_memcpy_nd(%a[0,0,0,{i}][1,1,1,1][0,0,0,1])
        {{metadata = @tag, id = {3*i} : i64}} : memref<2xi32>
      aiex.npu.dma_memcpy_nd(%b[0,0,0,{start}][1,1,{COLS},{DEPTH//2}][0,0,{K//2},1])
        {{metadata = @weights, id = {3*i+1} : i64}} : {weight_buf}
      aiex.npu.dma_wait {{symbol = @output}}''')
  dma = '\n'.join(transfers)
  return f'''module {{
  aie.device(npu2_1col) {{
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    func.func private @tag_weights(memref<1xi32>, {tile}, {tile}) attributes {{link_with = "kernel.o"}}
    aie.objectfifo @tag(%shim, {{%core}}, 1 : i32) : !aie.objectfifo<memref<1xi32>>
    aie.objectfifo @weights(%shim, {{%core}}, 1 : i32) : !aie.objectfifo<{tile}>
    aie.objectfifo @output(%core, {{%shim}}, 1 : i32) : !aie.objectfifo<{tile}>
    aie.core(%core) {{
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %end = arith.constant 9223372036854775807 : index
      scf.for %i = %c0 to %end step %c1 {{
        %a = aie.objectfifo.acquire @tag(Consume, 1) : memref<1xi32>
        %b = aie.objectfifo.acquire @weights(Consume, 1) : {tile}
        %c = aie.objectfifo.acquire @output(Produce, 1) : {tile}
        func.call @tag_weights(%a, %b, %c) : (memref<1xi32>, {tile}, {tile}) -> ()
        aie.objectfifo.release @tag(Consume, 1)
        aie.objectfifo.release @weights(Consume, 1)
        aie.objectfifo.release @output(Produce, 1)
      }}
      aie.end
    }} {{stack_size = 4096 : i32}}
    aie.runtime_sequence(%a : memref<2xi32>, %b : {weight_buf}, %c : {output_buf}) {{
{dma}
    }}
  }}
}}'''

def build() -> tuple[bytes,bytes]:
  compiler = XDNACompiler()
  with tempfile.TemporaryDirectory(prefix='xdna-weight-dma-') as tmp:
    root = pathlib.Path(tmp)
    (root/'design.mlir').write_text(design())
    (root/'kernel.c').write_text(f'''void tag_weights(const unsigned *tag, const unsigned *weights, unsigned *out) {{
  for (unsigned i=0; i<{WORDS}; ++i) out[i] = weights[i] ^ tag[0];
}}''')
    subprocess.run([compiler.peano+'/bin/clang','--target=aie2p-none-unknown-elf','-ffreestanding','-fno-builtin','-fno-unroll-loops',
                    '-O2','-fstack-size-section','-Werror','-c','kernel.c','-o','kernel.o'],cwd=root,check=True,timeout=180)
    subprocess.run([compiler.aiecc,'design.mlir','--peano='+compiler.peano,'--get-pdi','--get-npu-insts','--pdi-name=kernel.pdi',
                    '--npu-insts-name=insts.bin','--output-dir='+tmp],cwd=root,check=True,timeout=180)
    return (root/'kernel.pdi').read_bytes(),(root/'insts.bin').read_bytes()

def run(pdi:bytes, inst:bytes):
  rng = random.Random(42)
  with XDNA() as dev:
    dev.load(pdi,inst)
    a,b,c = (dev.alloc(4*words) for words in (2,B_WORDS,C_WORDS))
    for i,tags in enumerate(((0,0x13579bdf),(0x2468ace0,0),(0,0x89abcdef))):
      if i != 1:  # The middle call changes only the tag. The final call replaces B at the same address.
        weights = rng.randbytes(2*N*K)
        backing = bytearray(b'\x7b'*b.size)
        backing[4*GUARD:4*GUARD+len(weights)] = weights
        b.write(backing)
      tag_bytes = struct.pack('<2I',*tags)+b'\x3c'*(a.size-8)
      a.write(tag_bytes)
      expected = bytearray(b'\xa5'*c.size)
      c.write(expected)
      dev.run([a,b,c])
      for block,((col,start),tag) in enumerate(zip(BLOCKS,tags)):
        offset = 4*(GUARD+block*(GUARD+WORDS))
        for row in range(col,col+COLS):
          for k in range(start,start+DEPTH,2):
            word, = struct.unpack_from('<I',weights,2*(row*K+k))
            struct.pack_into('<I',expected,offset,word^tag)
            offset += 4
      actual = c.read(c.size)
      if actual != expected:
        ix = next(i for i,(x,y) in enumerate(zip(actual,expected)) if x != y)
        raise AssertionError(f'call {i+1}, output byte {ix}: expected {expected[ix]:02x}, got {actual[ix]:02x}')
      if a.read(a.size) != tag_bytes or b.read(b.size) != backing: raise AssertionError('input or guard bytes changed')
      print(f'call {i+1} passed: two {COLS}x{DEPTH} BF16 blocks, tags {tags[0]:08x}/{tags[1]:08x}, guards intact')

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--run',action='store_true',help='execute the compiled transport test on the NPU')
  args = parser.parse_args()
  pdi,inst = build()
  print(f'compiled PDI ({len(pdi)} bytes); instructions ({len(inst)} bytes), SHA-256 {hashlib.sha256(inst).hexdigest()}')
  if args.run: run(pdi,inst)
