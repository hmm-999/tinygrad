# Experimental AMD XDNA backend

`DEV=XDNA` runs generated tinygrad kernels on an AMD XDNA2 NPU through the Linux
`amdxdna` driver. The Python runtime uses `ctypes`, `fcntl.ioctl`, and memory
mapping. It does not load XRT, HRX, or FastFlowLM. The host still runs tinygrad's
scheduler, compilation, staging copies, and command submission.

This backend is experimental. It implements a general UOp renderer, compiler,
allocator, device, synchronous program execution, and TinyJit replay. Eligible
BF16 matrix projections can use a single-core direct DMA schedule or a two-core
packet schedule. Both fit in one column. The backend can
run the complete pretrained SmolLM2-135M-Instruct model with a short context,
including embedding lookup, all 30 transformer layers, and the vocabulary head.
This is a correctness milestone; scalar execution and synchronous staging remain
far too slow for interactive chat.

The renderer selects [direct DMA](#direct-dma-for-dense-bf16-matmuls) by
default for supported dense BF16 layouts. Set `XDNA_DIRECT_GEMM=0` when
reproducing the earlier packet, weight-panel and compute-tile measurements.

## Run it

The tested machine is a Ryzen AI 5 340, PCI `1022:17f0` revision `20`, with an
8-column / 4-compute-row AIE2P array and firmware `1.1.2.64`. Linux x86-64, an
existing `amdxdna` driver, and read/write access to `/dev/accel/accel0` are required.
The backend checks the PCI identity, array shape, and KMQ submission interface.
Other XDNA2 systems have not been validated.

`XDNA_CONTEXT_CACHE` controls the number of retained hardware configurations
(default 2, range 1–8). A value of 1 reproduces the previous single-context
behavior. These contexts consume shared NPU resources while the device is open;
the bound is a limit, not a reservation or a guarantee of available capacity.

The flake pins MLIR-AIE 1.4.5 and a hash-checked Peano compiler build. These are
**build tools**: they produce the device program, routing configuration, and DMA
instructions. The runtime submits those artifacts directly to the driver.

```sh
nix develop
python -m examples.xdna --probe
DEV=XDNA python -c 'from tinygrad import Tensor; print((Tensor([1, 2, 3])+7).numpy())'
DEV=XDNA python -m examples.xdna --steps 200
DEV=XDNA python -m examples.xdna --matmul
python -m examples.xdna --transformer
python -m examples.xdna --transformer --max-context 1024 --prefill 17
python -m examples.xdna --transformer --max-context 1024 --prefill 17 --kv-dtype float32
python -m examples.xdna_llm --verify --tokens 4
# Longer prompt, crossing the original 16-position boundary
python -m examples.xdna_llm --verify --tokens 4 --max-context 1024 \
  --prompt 'Paris is the capital of France. Berlin is the capital of Germany. Rome is the'
```

The training command runs a small two-layer network on XOR. It exercises random
initialization, matrix multiplication, tanh, gradients, parameter updates, and
JIT replay. It downloads no model or dataset.

`--matmul` checks streamed float32 projections of shape `[1,576] @ [576,1536]`
and `[16,576] @ [576,1536]`, plus an uneven shape, against NumPy. These exercise
the feed-forward dimensions of SmolLM2-135M without downloading its weights.
Reported times cover warmed JIT replay, host staging, synchronization, and result
readback; they are not token-generation speeds or NPU-only compute timings.

`--transformer` uses tinygrad's existing `TransformerBlock` with identical random
weights on CPU and XDNA. It checks a four-token prefill and one-token decode with
symbolic cache positions and TinyJit replay. It downloads no weights and does not
generate text. The example selects each device explicitly.

`examples.xdna_llm` downloads a revision-pinned, SHA256-checked 269 MB safetensors
checkpoint and its tokenizer files. It needs no Hugging Face, PyTorch, tokenizers,
or NPU runtime package. Use `--model /path/to/SmolLM2-135M-Instruct` to load an
existing directory. This example accepts a plain completion prompt, runs greedy
decoding, and stops at EOS or `--tokens`. Tokenization and the final argmax run on
the host; embedding selection and every layer producing the logits run on XDNA.
`--verify` compares all 49,152 logits and the chosen token against tinygrad CPU at
each step. The example selects devices explicitly; `DEV=XDNA` is unnecessary.
It defaults to a 1,024-position float32 KV cache. `--kv-dtype float16` saves cache
memory but can exceed the CPU comparison tolerance on some prompts.

`Tensor(..., device="XDNA")` selects the NPU explicitly. `XDNA:1` selects
`/dev/accel/accel1`. The backend does not silently move unsupported kernels to the
CPU. NumPy is used by the validation tests, not by the runtime.

## Follow a kernel through the code

1. [The renderer](../../tinygrad/renderer/xdna.py) receives tinygrad's lowered UOps
   and emits freestanding C for the AIE2P core. Existing tinygrad decomposition
   handles operations such as exp, log, and square root. Small C helpers cover
   truncation and float-to-64-bit-integer conversion missing from Peano's target.
2. Peano compiles that C to a tile object file. MLIR-AIE compiles an object-FIFO
   design connecting one shim tile to one or two compute tiles. It emits a **PDI** and
   **instruction stream** directly; no xclbin parsing or XRT packaging is needed.
3. [The device integration](../../tinygrad/runtime/ops_xdna.py) validates the
   executable metadata and argument signature, stages input bytes into a packet,
   and asks the raw runtime to execute it. Mutable arguments are copied back
   after completion. TinyJit replays this same program interface.
4. [The raw runtime](../../tinygrad/runtime/support/xdna.py) allocates GEM buffer
   objects, creates a context, loads the PDI, builds an ERT `START_CU` packet,
   submits it, and waits on a DRM timeline sync object. It checks the command's
   final state and synchronizes cache lines before exposing the result.

```text
Tensor graph → UOps → C + tile/DMA MLIR → Peano + MLIR-AIE
                                              ↓
                                  PDI + instruction bytes
                                              ↓
Python staging → ioctl(/dev/accel/accel0) → firmware → AIE compute tile
                                              ↓
                              DMA output + timeline completion
```

The Python runtime has no tensor-math implementation. Computation runs in the
compiled tile program. Host staging currently performs additional copies and is
a major optimization opportunity.

## Driver details that matter

- **ABI layouts:** ctypes sizes, alignment, every field offset, and ioctl numbers
  are checked against the flake's Linux C headers. DRM's current timeline-wait
  structure includes `deadline_nsec`; hard-coding an older layout can appear to
  work through kernel compatibility and still be wrong for the pinned ABI.
- **Device heap:** the firmware requires the 64 MiB heap to have 64 MiB virtual
  address alignment. The runtime reserves a larger address range, then uses
  `MAP_FIXED` only inside that owned reservation. Ordinary page-aligned `mmap`
  was accepted by GEM but rejected when firmware mapped the context's heap.
- **BO types:** host packets use `SHMEM`; PDI/instruction allocations use `DEV`
  suballocations of `DEV_HEAP`; command packets use `CMD`. GEM handles, host
  pointers, device addresses, and mmap offsets are different quantities.
- **Submission ABI:** this is the KMQ `ERT_START_CU` convention used by this
  MLIR-AIE design: CU mask, opcode 3, instruction address, word count, and packet
  addresses. It is not a universal argument layout for arbitrary xclbins.
- **Completion:** KMQ returns a sequence number backed by a DRM timeline sync
  object. The runtime uses `DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT`; an amdxdna-specific
  `WAIT_CMD` call is not assumed to work for every submission interface.
- **Cache visibility:** buffers are flushed before submission and invalidated
  after completion. On older KMQ drivers whose `FROM_DEVICE` path rejects normal
  BOs, the x86 `TO_DEVICE` flush path supplies writeback plus invalidation. Other
  failures propagate instead of being ignored.
- **Lifetime:** dispatches finish before returning, device operations are
  serialized, and failed or timed-out commands invalidate all cached contexts. Cleanup
  runs after tinygrad's final synchronization. Host timeline storage uses ordinary
  Python-owned memory so mapped-buffer destruction can inspect it after driver
  teardown. Reusing an opened device after
  `fork` is rejected before acquiring an inherited lock.
- **Configuration cache:** an LRU entry owns its hardware context, timeline sync
  object, PDI, instructions, and command BO. The key includes the exact PDI and
  instruction bytes plus the requested column count. New entries become usable
  only after configuration succeeds. Eviction destroys the context before freeing
  its PDI; recovery can require that PDI handle again. Ordinary argument BOs and
  the client heap are shared between sequential dispatches.
- **Resource pressure and cleanup:** only context-creation resource errors may
  evict another idle entry and retry. Firmware can report exhaustion as `EINVAL`,
  so this bounded retry also covers that status, but never configuration failures
  or timeouts. If teardown fails, subsequent loads are rejected. Failure recovery
  closes the fd before releasing buffers whose context could not be destroyed.

For a raw query without creating a tinygrad device:

```python
from tinygrad.runtime.support.xdna import XDNA, Firmware

with XDNA() as device:
  print(device.metadata.cols, device.metadata.core.row_count)
  print(device.query(8, Firmware).major)
  buffer = device.alloc(4096)
  buffer.write(b"hello")
  print(buffer.read(5))
```

Allocating and mapping a buffer does not execute arithmetic. Execution also
requires a PDI and matching instruction stream, which the compiler produces.

## Current coverage and limits

The hardware suite checks elementwise arithmetic, reductions, small and streamed
matrix multiplication, softmax, square root, exp, slicing/padding, transpose, integer
arithmetic, low-precision storage conversions, random bits, attention, gradients,
assignment, context switching, and replay with changing inputs. Floating-point
results are checked with tolerances against independent references.

- Each tile invocation stages at most **16 KiB** of arguments per packet. Two FIFOs
  and an explicit **8 KiB stack** occupy tile data memory. Compiler stack reports
  conservatively bound generated frames, with 1 KiB reserved for support code.
  The linker also checks tile program-memory capacity.
- GEMM, grouped matvec and window kernels submit up to **16 packets per driver
  command**, with separate input/output host BOs of up to **256 KiB** each.
  Compact BF16 projection and FP32 matvec results use the 16 KiB output BO.
  Each active tile consumes one packet at a
  time. Unbatched kernels retain their smaller BOs and cache-sync footprint.
  Packet sizing covers both input storage and the complete output tile. Small-K
  matrices can have a larger output than input; `[5,2] @ [2,2000]` is a regression
  case for this bound.
- Automatic loop upcasting is disabled for XDNA's scalar path because duplicating
  transcendental expressions can overflow instruction memory. Explicit kernel
  options and beam-search candidates remain subject to the compiler's limits.
- Larger kernels can split a provably independent outer loop with nonnegative
  affine memory indices. Tested examples include 100,003-element pointwise work
  and reductions over 2,003 rows. Masked tails preserve untouched output bytes.
- Nested loop windows can select heads and token regions separately, using the
  current symbolic cache position to compute staging offsets. A complete reduction
  over a small slice of a large allocation can also fit in a single window.
  Proven constant strides allow the runtime to pack only the selected elements.
  The backing allocation does not have to fit in tile SRAM. See the context
  extension below for its bounds and control-flow checks.
- During single-token decode, a grouped FP32 matrix-vector kernel can stream the
  occupied prefix of a value cache and share each attention score across up to
  32 output channels. See [decode attention over the live cache prefix](#decode-attention-over-the-live-cache-prefix).
- Float32 and explicitly widened BF16 matrix multiplication can stream both inputs and keep partial
  sums on the tile across reduction chunks. Transposed input storage and uneven
  tails are supported, including reductions split across head and head-dimension
  axes. Batched matrices use the general renderer when their windows fit; the
  streamed GEMM recognizer does not yet support them or fused epilogues.
- XDNA scheduling preserves reduction outputs and transformed product operands
  as intermediate buffers. This prevents normalization, activation functions, or
  output views from becoming unsupported fused matrix kernels. The expanded
  multiply tensor stays fused with its reduction; it is never materialized just
  to separate these operations. This conservative choice adds dispatches.
- Masked contiguous float32 row gathers with int32 indices can stream large
  embedding tables. The NPU requests rows and the host transports their bytes;
  this is not direct device DMA from arbitrary embedding rows. Arbitrary large
  non-affine gathers and reductions whose working set cannot fit in a window
  remain unsupported outside the matrix streamer. The conservative
  tiler raises `NotImplementedError` for these cases. An optimizer can flatten
  an otherwise simple matrix operation into a non-affine access pattern.
  Bounded non-affine accesses can retain their entire access window if that
  window fits the packet alongside the other arguments; grouped-query attention
  uses this for shared key/value heads.
- Float32 and integer arithmetic are supported within compiler/code-size limits.
  BF16 storage and generic arithmetic use explicit widening/rounding, and typed
  GEMM uses guarded native products with FP32 accumulation (described below).
  Float16 uses tinygrad's software decomposition, which flushes subnormal values
  to zero. Float64 arithmetic is rejected.
  Out-of-range float-to-integer conversion has no specified result, as with the
  generated C casts.
- Overlapping writable parameter views are rejected because independently
  staged copies cannot preserve arbitrary aliasing dependencies.
- There is a bounded cache of live kernel contexts per device instance. The driver
  chooses placement and can time-share partitions; retaining a handle does not
  promise a dedicated physical column. Program switches occur only between
  complete calls, and every GEMM explicitly resets its initial accumulator.
  Dispatch timing includes host synchronization
  and is not a device-cycle measurement. This implementation does not establish
  that the NPU is faster than the CPU or GPU for a workload.

## How a large matrix fits

[The matrix recognizer](../../tinygrad/renderer/xdna_gemm.py) accepts a specific
loop pattern: zero an accumulator, sum products over K, then write one output
element. It checks loop nesting, affine input strides, dense output indexing,
and argument bounds. Other graphs continue through the general renderer.

For `C[M,N] = A[M,K] @ B[K,N]`, the runtime packs at most `A[4,64]` and
`B[64,32]` into each packet. Up to `4*32` float32 partial sums remain in the
compute tile's memory. Every output tile starts with an explicit reset, including
JIT replay and execution after replacing a hardware context. The host only copies
storage bytes; the tile performs every multiply and add.

For the one-token 576-to-1536 projection, the weights occupy 3,538,944 bytes but
each packet occupies 8,512 bytes. The matrix streamer sends `48*9 = 432` packets
in **27 synchronous submissions**. The 16-token projection sends 1,728 packets
of 9,280 bytes in **108 submissions**. Intermediate-buffer copies add separate
submissions. Scalar arithmetic, repeated weight transfers, and submission
overhead still limit speed. The implementation does not yet use the NPU's matrix
instructions or other compute tiles.

### Packet batching and storage copies

The core's existing loop consumes distinct packets from its FIFO. The runtime
sequence now transfers 16 consecutive packets in one DMA operation and waits for
their outputs before the host reuses the BOs. This is still one `START_CU` command
and one timeline completion per batch. The FIFO element size and depth remain
unchanged. The compiler accepts at most 256 KiB per direction; batch size is part
of the validated executable metadata and compiler cache key.

Batches may cross output-tile boundaries. Each packet keeps its existing reset
flag, and the host records which packet completes each output tile. A reduction
may also cross a batch boundary, retaining its accumulator on the NPU. Unused
tail packets have zero rows, columns, depth, and reset, so they leave that state
alone. The device lock covers the whole matrix operation. Output poisoning,
cache synchronization, error handling, and reduction order are preserved.

The [MLIR-AIE DMA documentation](https://xilinx.github.io/mlir-aie/1.4.5/AIEXDialect/)
describes contiguous transfers and causal completion: this core releases its
consumed input before releasing the corresponding output, so waiting for the
complete output batch also permits reuse of its input buffer and descriptors.

Host packing now uses unsigned storage views for contiguous, transposed, and
strided copies. It copies raw bits in native memoryview operations rather than
calling Python once per element. Views stop at the final selected element;
clipped windows and gaps remain protected. Tests include NaN payloads, signed
zero, unaligned addresses, broadcast strides, and canaries around output buffers.

On the tested Ryzen AI 5 340, a warm TinyJit replay with readback and lightweight
runtime profiling gave the following wall times. The baseline is commit
`86a8eb515`; both paths use the same seeded float32 inputs and scalar tile math.
These are individual measurements, with host-load and compiler-cache effects,
not throughput guarantees or a comparison against other hardware.

| Operation | Before | After batching and bulk copies |
| --- | ---: | ---: |
| `[1,576] @ [576,1536]`, transposed weight storage | 0.438 s | 0.266 s |
| `[16,576] @ [576,1536]`, transposed weight storage | 2.017 s | 1.414 s |
| `[1,576] @ [576,49152]`, vocabulary projection | 7.290 s | 3.840 s |
| One-query GQA, 9 query heads / 3 KV heads, 1,009 keys, width 64 | 1.911 s | 0.841 s |

Maximum numerical errors against NumPy were unchanged in each case. The
vocabulary projection's packing time fell from 1.243 s to 0.657 s. In the final
attention measurement, kernel reconfiguration still consumed about 0.447 s of
the 0.841 s total. The host call timing returned by a program excludes its packing
work, so wall-time measurements are required to assess these changes.

## Transformer block validation

The block example uses width 576, feed-forward width 1536, nine query heads,
three key/value heads, and head dimension 64. It exercises RMSNorm, the query /
key / value projections, RoPE, causal grouped-query attention, output projection,
SwiGLU, and both residual additions through the normal model API.

Weights and activations are float32; the model's existing KV cache uses float16.
The baseline test uses a **16-position cache**, compares every block output and cache
against CPU, and checks that writes leave the prefix and suffix outside the
updated positions unchanged. Decode positions are a bound symbolic variable,
so JIT replay must use the new position rather than the capture-time value.
The final cache slot and reuse from position zero are checked too. The jump to
the final slot is a bounds test, with the intervening entries left zero.

Two compiler details make this possible. Scheduling dependencies carried by
`AFTER` must not be mistaken for numerical dependencies when bounding indices.
Also, a scalar reduction accumulator can be initialized inside nested loops if
those loops are guaranteed to execute and the initialization is unconditional.
Conditional or possibly empty initialization paths are rejected.

This validates one block with random weights. It does not validate pretrained
model quality, all layers together, embedding lookup, or the vocabulary
projection. The scalar single-tile implementation
also remains slow: block timings include host copies, compilation when needed,
and context switches, and must not be quoted as full-model generation speed.

The extended tests use **1,024-position caches** in float16 and float32, with a
17-token prefill. They check
decode at positions 17–20, JIT replay at position 1,023, and reuse from position
zero, including exact preservation of all untouched cache storage. The gap before
the final slot remains zero, so that step is a bounds test rather than a filled
1,024-token conversation. Separate attention cases use dense nonzero K/V history
of length 1,009 and 17 causal queries in both storage precisions, compared against
NumPy.

## Pretrained model execution

[The full-model example](../../examples/xdna_llm.py) uses
[`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).
The loader maps ordinary dense Llama safetensors to tinygrad's existing model and
preserves the tied embedding/output weights. It explicitly rejects unsupported
RoPE scaling, quantization, sliding attention, and multi-device loading. Checkpoint
bfloat16 weights are widened once on the CPU to float32, then copied to the NPU.
Activations and, by default, KV storage are float32. The example initializes the
same cache dtype on both devices; the shared Transformer keeps its usual float16
default. `--kv-dtype float16` selects the smaller cache explicitly.

`--linear-dtype bfloat16` is an experimental, explicit precision mode for the
seven ordinary dense projections per block and the output head (211 in SmolLM2).
It rounds projection weights once on the CPU and uploads the same BF16 bytes to
the selected device. Each projection rounds its input to BF16, then widens both
operands before FP32 multiplication and accumulation. Bias, embedding, normalization,
attention, and projection output stay FP32; KV storage remains independently
selected. The CPU reference uses exactly the same policy. The output head receives
a separate narrowed tensor so tied embeddings retain FP32 storage. Unsupported
selected modules, grouped/quantized/scaled projections, and sharded weights are
rejected before replacing any module. This helper is local to the example.

`--linear-dtype bfloat16-residual` uses the same BF16 weights and splits each
FP32 activation into three terms. It rounds the activation to BF16, subtracts
the widened value in FP32, then repeats for the middle and low terms. It stacks
the three terms into a single matrix, multiplies by the shared weights, and
adds the three FP32 output rows, followed by the bias. One decode token uses
three of the four matrix rows that one AIE core can process in a packet. Each
term's outputs are contiguous so the final addition can stream them. For
prefill, each input token contributes three rows.

Use `--device 'KFD+AMD:LLVM'` for the existing AMD GPU backend. The full target
selects its interface and renderer; no backend or driver modification is performed.
`--verify` uses the same full-logit tolerances for all three projection modes. A matching
greedy token alone does not pass. Small FP32 differences before BF16 activation
rounding can cross a rounding boundary, so BF16 full-model agreement requires its
own validation; successful isolated BF16 GEMMs do not establish it.

On the 17-token comparison prompt below, single-term BF16 prefill failed
the unchanged `rtol=2e-4, atol=2e-4` full-logit check on **both** devices. Maximum
absolute differences from the same-precision CPU reference were 0.143043 on XDNA
and 0.129868 on `KFD+AMD:LLVM` (`gfx1152`). Both selected the same first greedy
token as CPU. The NPU profile observed 211 BF16 GEMM calls, confirming that all
selected projections reached the typed path. Each run stopped on failed prefill;
neither provides a validated BF16 decode-throughput result. FP32 remains the
default. These failures are retained in the comparison, without relaxed tolerances
or GPU backend changes.

An untimed projection-boundary diagnostic found the first differing rounded
activation at block 0's attention output projection: one of 9,792 BF16 words on
GPU and two on NPU differed from CPU. Pre-round maximum FP32 differences were
2.24e-7 and 2.09e-7 respectively. Both devices' narrowing matched independent
ties-to-even rounding. Replaying each projection with its exact captured target
input/weight bits passed against both NumPy and tinygrad CPU at the unchanged
tolerance. This is evidence of earlier arithmetic differences reaching BF16
rounding, rather than a conversion error at that boundary. The diagnostic inserts
materialization boundaries and changes fusion; it does not establish the cause
of every later logit difference or validate the original timed graph.

The default prompt is `The capital of France is`. The original **16-position,
float16-cache baseline** completed ` Paris. Paris is`, with matching CPU and NPU
greedy tokens at every step. This covered prefill, decode, JIT capture, and replay.
The measured prefill took 152 seconds and the three decode steps took 89–90 seconds each,
including compilation when needed, staging, and readback.
These are full-model wall times, not compute-only measurements or FastFlowLM
performance. Warm compiler caches and host load affect subsequent runs.

The **1,024-position float32-cache comparison** used the 17-token prompt
`Paris is the capital of France. Berlin is the capital of Germany. Rome is the`
and completed ` capital of Italy.` in both runs. The baseline is `86a8eb515`;
the updated path batches GEMM packets and uses bulk storage copies. All 49,152
logits passed the same float32 tolerance at each step, with matching CPU greedy
tokens through JIT replay. Reported maximum logit differences were unchanged:

| Phase | Token | Before | After | Maximum absolute logit difference |
| --- | --- | ---: | ---: | ---: |
| Prefill, 17 input tokens | ` capital` | 319.99 s | 221.78 s | 0.00009155 |
| First decode, position 17 | ` of` | 131.44 s | 69.32 s | 0.00007915 |
| JIT capture, position 18 | ` Italy` | 125.47 s | 69.18 s | 0.00005746 |
| JIT replay, position 19 | `.` | 127.49 s | 68.57 s | 0.00005341 |

Mean decode time fell from **128.13 s to 69.02 s**, approximately **1.86× faster**.
These NPU inference wall times exclude model loading and CPU-reference execution
and include staging, compilation when needed, and readback. The two columns use
the same checkpoint, prompt, context capacity, and cache dtype; they are single
runs rather than a statistical benchmark. Host load and compiler caches affect
timings. Comparisons with the earlier 16-position half-cache run also change
configuration. This validates a short populated sequence in a larger allocation,
not a filled 1,024-token model run.

With FP32 projection inputs, one-token decode needs 1,728 matrix packets per
transformer layer and 13,824 for the vocabulary head. Batching reduces their
**65,664 driver submissions to 4,194 per token**: 111 per layer and 864 for the
head. Copies and other operations add their own submissions. This count reduction
does not imply the same throughput increase; scalar computation, packing, and
kernel reconfiguration still take time.

Float32-cache comparisons use `rtol=2e-4, atol=2e-4`; the optional float16 cache
retains `rtol=1e-3, atol=5e-3`. Both require finite logits and identical greedy
tokens. The initial half-cache run had maximum logit differences of 0.00343 for
prefill and 0.00425 for decode. A float32-cache diagnostic reduced the prefill
maximum to 0.000079. Half conversion uses rounding to nearest even and flushes
subnormals to zero; small differences entering the cache can also round to
adjacent half values and accumulate through the layers.

A 17-token prompt with a 1,024-position half cache passed the first two steps but
failed the third: 7 of 49,152 logits exceeded its tolerance, with a maximum error
of 0.00704 among those failures. The threshold was not relaxed. This is why the
example now defaults to float32 cache storage. These tolerances are regression
bounds, not a model-quality guarantee for arbitrary prompts.

The example defaults to a **1,024-position cache**, and the prompt plus decode
inputs must fit. For this model, float32 K/V storage uses 1,536 bytes per position
per layer: **45 MiB** across 30 layers at this capacity. Float16 halves that to
22.5 MiB. Weights, activations,
staging allocations, and the CPU reference model use additional memory.
It is a plain completion demonstration, not a full chat
interface or a long-context benchmark. Decode uses TinyJit with a symbolic cache
position. The first decode executes normally, the second captures, and subsequent
decodes replay the captured programs with updated inputs and positions.

### Reusing hardware contexts

The runtime retains two configurations by default, with an optional bound of up
to eight. Repeating the same 17-token pretrained-model prompt with the same
1,024-position float32 KV cache produced ` capital of Italy.` again:

| Phase | Single context (`634aab8a5`) | Two entries |
| --- | ---: | ---: |
| Prefill, 17 input tokens | 221.78 s | 177.67 s |
| First decode, position 17 | 69.32 s | 26.60 s |
| JIT capture, position 18 | 69.18 s | 26.00 s |
| JIT replay, position 19 | 68.57 s | 24.88 s |

Mean decode time fell from **69.02 s to 25.83 s**, approximately **2.67× faster**.
All 49,152 logits passed the unchanged float32 comparison at every step; greedy
tokens and reported maximum errors matched the baseline. These are single-run
NPU inference wall times with the same scope as the previous comparison. The
remaining scalar compute and staging costs still prevent interactive chat.

Warmed JIT microbenchmarks include staging, synchronization, and readback, and
check the same NumPy references:

| Workload | Single context (`634aab8a5`) | Two entries | Eight entries |
| --- | ---: | ---: | ---: |
| `[1,576] @ [576,1536]`, contiguous weights | 0.246 s | 0.104 s | 0.113 s |
| `[16,576] @ [576,1536]`, transposed weights | 1.414 s | 1.228 s | 1.284 s |
| `[1,576] @ [576,49152]`, transposed weights | 3.839 s | 3.676 s | 3.688 s |
| One-query GQA, 1,009 populated KV positions | 0.840 s | 0.390 s | 0.379 s |

These are single runs, not confidence intervals. Eight entries did not show a
consistent advantage across these workloads, so two remains the default.
The projection's two warmed loads were cache hits. Attention's six loads took
about 7 ms with two entries and 0.08 ms with eight, compared with 447 ms before.
Thus retaining contexts can improve misses as well as hits.

The [driver resource solver](https://github.com/torvalds/linux/blob/v7.3/drivers/accel/amdxdna/aie2_solver.c)
drops its requested clock level when the last context is removed. The next
creation raises it again for the current QoS. Under default power mode, the
[unchanged-level shortcut](https://github.com/torvalds/linux/blob/v7.3/drivers/accel/amdxdna/aie2_pci.c)
avoids that transition when another context remains. NPU4 uses synchronous
[SMU commands](https://github.com/torvalds/linux/blob/v7.3/drivers/accel/amdxdna/aie_smu.c)
with a 20 ms response polling interval. This is consistent with the measured
miss improvement; it is not a measurement of each transition's cost or evidence
of a full device power cycle.

A CPU-only trace of the compiled SmolLM2 schedule found 666 program calls and
16 distinct `(PDI, instructions, columns)` keys per decode. Simulated cold LRU
miss counts were 576 with one or two entries, 486 with four, and 366 with eight.
The trace executes no NPU math and measures reuse opportunities only. It does
not include the driver's clock transitions, so hit rate alone would miss much
of the observed benefit of retaining a second context.

### How larger cache windows work

The original 16-position restriction came from staging geometry, not the driver's
allocation limit. With a larger cache, adjacent heads are farther apart in memory.
The first tiler included those unused gaps in its contiguous argument envelope.
Symbolic cache positions could also make a small access look as large as every
possible position combined.

[The window planner](../../tinygrad/renderer/xdna_window.py) fixes a prefix of
nested loops and stages a bounded region for the remaining work. It serializes
checked integer address expressions, so the host computes byte-copy offsets from
the actual loop coordinates and JIT scalar values. Arithmetic on tensor values
still runs on the NPU. The kernel receives the coordinates and window bases in
the packet header, and the runtime clips transfers to each backing allocation.
Read-modify-write staging preserves bytes outside the selected cache update.

Some reductions read one channel across all tokens. In the float32 cache, those
values are 64 elements apart: a 1,024-token channel spans almost 256 KiB but
contains only 4 KiB of values. The planner proves constant strides and offsets
for all accesses, then uses their greatest common divisor to remove the gaps.
The runtime copies only those elements and clips padded positions to the backing
allocation; the generated kernel divides its relative index by the proven stride.
Strided stores copy back only selected elements, preserving intervening bytes.
The reduction itself remains whole on the NPU. This currently uses host packing;
a future strided-DMA implementation could transport the same regions directly.

Grouped-query attention also introduces divisions and remainders when reshaping
a symbolic sequence length. The planner uses declared loop bounds to prove, for
example, `(head * length + token) % length == token` when `0 <= token < length`.
It preserves loop identities through simplification and rejects address arithmetic
that could overflow. Tiling a reduction across its accumulator lifetime is
rejected; a bounded reduction slice is executed whole. Dynamic windows currently
support scalar accesses and int32 scalar parameters, at most eight selected loop
axes and 16 parameters, and backing allocations smaller than 2 GiB each. Header
coordinates and address expressions must remain representable as signed int32.

### What FastFlowLM does

The sources inspected here are pinned to FastFlowLM commit
[`f2122e352775`](https://github.com/ROCm/FastFlowLM/tree/f2122e352775a3f995d644dcac3e6fc028586bcf).
Its [generic decode attention design](https://github.com/ROCm/FastFlowLM/blob/f2122e352775a3f995d644dcac3e6fc028586bcf/flm-dev-kit/FLM_Xclbin/generic_decoding_layer/README.md#kv-path)
keeps K/V history in DDR and streams 16-token chunks through memory and compute
tiles. Paired compute cores implement online softmax: running maxima, rescaling,
normalization sums, and weighted values carry across chunks. The full history
does not need to reside in compute-tile SRAM, and attention need not materialize
the full score matrix.

The [Llama engine](https://github.com/ROCm/FastFlowLM/blob/f2122e352775a3f995d644dcac3e6fc028586bcf/flm-dev-kit/FLM_DLL/detail/llama_npu/llama_npu.cpp)
allocates a bf16 cache BO per layer, constructs DMA/control sequences, and can
execute the layers as a run list when preemption is disabled. Its
[developer kit](https://github.com/ROCm/FastFlowLM/tree/f2122e352775a3f995d644dcac3e6fc028586bcf/flm-dev-kit)
also contains model-specific kernels and a Q4NX weight-layout converter.

The tinygrad backend stages bounded tensor regions and materializes attention
intermediates. Its BF16 GEMMs can run on two compute tiles concurrently with
one synchronous host submission per packet batch. GEMM/window batching, bulk
host copies, and guarded BF16 vector products are implemented. Fused online
attention, direct strided DMA, and native matrix instructions remain separate
performance work. The emulated FP32 vector GEMM candidate is diagnostic only, with the
accuracy limits documented below. No FastFlowLM, XRT, or HRX library is linked
into this runtime.

This is compatible with a compiler backend. An XDNA overlay contains executable
code for fixed compute processors plus stream-switch configuration; its control
instructions arrange data movement. Compiling it does not synthesize new FPGA
logic or require turning the NPU into a GPU. A more capable tinygrad compiler can
generate fused programs distributed across tiles and submit them through the
same raw driver interface.

There are also different kinds of caching. The compiler's artifact cache avoids
recompilation, the hardware-context cache avoids repeated setup, and the model's
KV cache stores earlier attention keys and values. The first two reuse programs,
not their results. FastFlowLM's generic decoder still streams weights from DDR
for each layer invocation; its parallel tile layout, packed low-precision weights,
and overlapped DMA are substantial differences from our scalar float32 path.

The pinned Peano toolchain compiles the experimental AIE2P vector kernels using
`mul_elem_32_accuracy_safe` from `<aie2pintrin.h>` without a host runtime library.
That multiply decomposes FP32 operands into BF16 components; it is not a promise
of IEEE-identical FP32 behavior. The hardware experiments below confirm numerical
differences, so the normal backend retains its existing scalar path. AMD documents
[FP32 emulation](https://docs.amd.com/r/en-US/xapp1406-aie-ml-fp-computation/Emulating-FP32-Multiplication-on-AIE-ML),
[subnormal flushing](https://docs.amd.com/r/en-US/xapp1406-aie-ml-fp-computation/Impact-of-Sub-Normal-Flushing-to-Zero),
and [accumulator limitations](https://docs.amd.com/r/en-US/xapp1406-aie-ml-fp-computation/Effect-of-Hardware-Accumulator).
Both scalar and vector results need cancellation, exponent-boundary,
exceptional-value, and full-model validation.

### How embedding lookup fits

The float32 embedding table occupies about 108 MiB, much larger than tile SRAM.
[The gather recognizer](../../tinygrad/renderer/xdna_gather.py) accepts only a
masked, contiguous row lookup with a zero fallback and proven bounds. Disabling
the generic GPU reduction-splitting heuristic for XDNA allows the embedding's
masked reduction to simplify into this lookup.

Execution has two phases. The NPU validates token IDs and returns requested row
numbers. The host validates those requests against the table bounds and transports
at most four rows of 512 features per packet. The NPU copies valid values or writes
zeros for invalid IDs. Row selection stays on the NPU; Python performs bounded
byte movement. The protocol resets selected rows for every token batch, preserves
float32 storage bits, and handles row and feature tails. Tests cover negative,
out-of-range, repeated, and changing JIT indices, plus corrupt device requests.

## Repeatable performance and precision experiments

The [matrix benchmark](../../examples/xdna_bench.py) performs three warmup calls,
including compilation and JIT capture, then records five replay samples per shape.
Every sample uses the existing NumPy tolerance, and a changed-input replay checks
for stale output. It reports all samples, median, range, and maximum absolute
error. Upload and CPU-reference computation are outside the timed region;
staging, synchronization, and output readback are inside it.

```sh
nix develop
python -m examples.xdna_bench --device XDNA --repeats 5 --output /tmp/xdna-bench.json
python -m examples.xdna_bench --device 'KFD+AMD:LLVM' --repeats 5 --output /tmp/gpu-bench.json
python -m examples.xdna_llm --model /tmp/smollm2-135m-instruct \
  --verify --tokens 4 --max-context 1024 --kv-dtype float32 \
  --prompt 'Paris is the capital of France. Berlin is the capital of Germany. Rome is the' \
  --profile /tmp/xdna-profile.json
```

Repeat both matrix commands with `--input-dtype bfloat16` for matched BF16
inputs and FP32 products/accumulators. CPU references independently round the
inputs first. The report records the requested target, resolved renderer/interface,
precision, per-shape validation and failures. A failed case remains failed rather
than contributing a successful speedup. Device synchronization failure skips the
remaining cases. Warmups finish before replay timing begins.

For full-model comparisons, repeat the model command with `--device 'KFD+AMD:LLVM'`
and a separate profile path. Use eight generated tokens for five decode replays,
keeping model, prompt, cache capacity and both precision options equal. GPU
profiles report whole-phase wall time and validation; their empty XDNA categories
do not represent GPU kernel time. Device initialization/model upload and CPU
reference execution are outside inference timing. Prefill includes any required
compilation and is not a warmed prefill benchmark.

The local Radeon 840M (`gfx1152`, four compute units) ran through the existing
KFD/LLVM backend. With the pinned SmolLM2 checkpoint, the 17-token prompt above,
FP32 projections and KV cache, capacity 1,024, and eight generated tokens, both
devices completed ` capital of Italy. Paris is the capital`. All eight full-logit
and greedy-token checks passed at `rtol=2e-4, atol=2e-4`; each run's largest
absolute logit difference was 0.000103.

| Existing backend | Prefill wall time | Five warm decode replays, median (range) |
| --- | ---: | ---: |
| AMD GPU, KFD + LLVM | 2.538 s | 0.014317 s (0.013715–0.014820 s) |
| Raw XDNA, FP32 | 175.302 s | 21.223544 s (20.842416–21.312043 s) |

These are one profiled model run per device, with five successive decode positions,
not five independent model runs. Replay medians correspond to about 69.85 and
0.0471 tokens/s on this short workload. Timings include host execution, staging,
synchronization, readback, and profiler overhead. The FP32 XDNA implementation
uses one compute tile and thousands of submissions per token; this compares
existing backends, not peak silicon capabilities or FastFlowLM. GPU backend and
driver code were left unchanged. The single-term BF16 full-model failures described above
remain failed results and are excluded from validated throughput comparisons.

On the NPU, three-term BF16 projections with 192-deep tiles (`d198acf7e`) generated the same
eight tokens. All 49,152 logits and the greedy token passed the same-precision
CPU comparison on all eight steps (`rtol=2e-4, atol=2e-4`, largest absolute
difference 0.00004673). A separate CPU check compared the three-term arithmetic
with the original FP32 model on the same token sequence. All eight full-logit
checks passed there too, with a largest absolute difference of 0.00008011.
The checkpoint, prompt, cache and timing scope matched the FP32 run above.
This was one timed run per configuration.

| Raw XDNA on SmolLM2-135M | FP32 | Three-term BF16 | Three-term BF16 with compact output |
| --- | ---: | ---: | ---: |
| Prefill, 17 input tokens | 175.30 s | 90.54 s | 73.19 s |
| Median warm decode, five replays | 21.22 s/token | 11.75 s/token | 10.10 s/token |
| GEMM driver submissions per decode token | 4,194 | 1,458 | 1,458 |

With compact output, warm decode ranged from 10.00 to 10.41 s/token (median
0.099 tokens/s). All eight full-logit checks passed again, with the same greedy
tokens and maximum absolute differences at each step. The median replay spent
5.03 s in the 211 matrix programs, 2.34 s in windowed programs and 2.03 s in
generic programs. These times include host work, submission and readback. All
three configurations used one NPU compute tile.

An intermediate run used the compact output FIFO with the original 256 KiB
output buffer. It passed all eight checks at 77.02 s prefill and a 10.40 s
decode median. The two compact configurations had overlapping decode ranges.
Their prefill matrix-program times were 56.26 and 56.45 s respectively.
Variable graph preparation and compilation costs affect the overall prefill.

```sh
nix develop -c python -m examples.xdna_llm --device XDNA --model /tmp/smollm2-135m-instruct \
  --linear-dtype bfloat16-residual --tokens 8 --max-context 1024 --kv-dtype float32 --verify \
  --prompt 'Paris is the capital of France. Berlin is the capital of Germany. Rome is the' \
  --profile /tmp/xdna-two-tile-model.json
```

The matching matrix runs used seed 42, three synchronized warmups and five timed
replays per case. All 24 device/precision/shape cases passed every NumPy check at
`rtol=3e-4, atol=2e-4` and the changed-input replay. Median wall times below are
milliseconds, including synchronization and output readback, not device-only
kernel latency. `Bᵀ` means the same logical right operand uses transposed storage.

| M × K × N | B storage | NPU FP32 | GPU FP32 | NPU BF16 | GPU BF16 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 576 × 1,536 | ordinary | 111.972 | 2.107 | 50.595 | 2.138 |
| 1 × 576 × 1,536 | Bᵀ | 115.863 | 1.989 | 42.563 | 2.068 |
| 16 × 576 × 1,536 | Bᵀ | 1,265.378 | 1.999 | 217.000 | 2.053 |
| 1 × 576 × 49,152 | Bᵀ | 3,635.415 | 2.022 | 1,649.694 | 4.894 |
| 5 × 129 × 67 | Bᵀ | 7.152 | 1.980 | 2.910 | 2.005 |
| 5 × 2 × 2,000 | ordinary | 9.827 | 2.001 | 6.465 | 1.982 |

FP32 and BF16 rows have different rounded values; the two devices within each
precision use identical input storage. These isolated BF16 passes are compatible
with failed full-model comparisons: a matrix test supplies identical rounded
inputs, while each model independently computes the activations it rounds.

The optional [profiler](../../examples/xdna_profile.py) records each inference phase
by GEMM, grouped matvec, gather, windowed, and generic programs. `raw_run_s` includes synchronization,
submission, and waiting; it is **not device-only compute time**. `other_program_s`
is the remaining program time, including packing/copies/checks/control flow.
`other_inference_s` includes graph preparation and compilation outside programs.
The timings are nested, so do not add `raw_run_s` to inclusive program time.
CPU validation runs outside the timed phase and has a separate saved pass/fail
status, tolerances, maximum error, and greedy-token comparison. Profiling restores
its hooks even after failure and includes its own measurement overhead.

With the same 17-token prompt and float32 cache, all four scalar model steps passed.
The measured breakdown was:

| Phase | Total | GEMM | Windowed | Generic | Outside programs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 179.052 s | 170.667 s | 4.389 s | 2.562 s | 1.428 s |
| JIT decode replay | 24.971 s | 17.267 s | 6.447 s | 0.739 s | 0.516 s |

Gather took under 0.01 s in each phase. GEMM accounts for about 95% of prefill
and 69% of replay. Replay uses 4,194 matrix submissions and 17,760 windowed
submissions. These measurements precede window batching below. Faster matrix
arithmetic and fewer window submissions address separate parts of the cost.

### Two compute tiles per BF16 projection

For a BF16 projection with a 192-deep K tile and an output width divisible by
64, the compiler gives adjacent 32-column blocks to compute rows 2 and 3 of
the same column. Each core runs the same arithmetic kernel with its own local
accumulator. A result stays on its assigned core through the entire reduction,
including across submissions.

Each core has its own input and output FIFO. A 16-packet driver submission
gives eight contiguous slots to each core, with distinct DMA descriptors for
the four streams. The control program waits for both output transfers before
the host reads back scores. The existing raw driver interface and one-column
context handle this layout. [MLIR-AIE DMA synchronization](https://github.com/Xilinx/mlir-aie/blob/main/programming_guide/section-2/section-2d/DMATasks.md)

Run the model command above with a separate profile path for each layout.
Set `XDNA_SINGLE_TILE=1` in the environment of a fresh Python process for the
one-tile control. The default selects eligible two-tile kernels. In each
profile phase, `gemm_compute_tiles` records how many matrix programs actually
ran with each compiled tile count.

On the 17-token comparison prompt, all 211 BF16 projections used the selected
layout on every step. Both runs generated the same eight tokens and passed all
49,152 logits at each step against CPU (`rtol=2e-4, atol=2e-4`). The largest
absolute error in either run was 0.00004673.
A second two-tile run used a 64-position cache and the five-token prompt
`The capital of Japan is`. It generated ` Tokyo.` followed by two newline
tokens. All four full-logit checks passed through JIT replay.

| SmolLM2-135M, three-term BF16 | One compute tile | Two compute tiles |
| --- | ---: | ---: |
| Prefill wall time | 73.13 s | 53.75 s |
| Warm decode, median of five replays | 10.14 s/token | 8.16 s/token |
| Warm decode range | 10.05–10.36 s/token | 7.65–8.73 s/token |
| Matrix program time per warm replay, median | 5.04 s | 3.44 s |
| Matrix driver submissions per decode token | 1,458 | 1,458 |

This comparison used one profiled run per layout on the same checkout. Prefill
includes any compilation required by that run. Median decode throughput rose
from 0.099 to 0.123 tokens/s. In the two-tile median replay, windowed programs
took 2.23 s and generic programs took 1.87 s.

In a separate alternating NPU comparison, the three-row, 576-to-49,152
vocabulary projection took 1.013 s on one tile and 0.644 s on two (medians
of five samples each). Both used the same 4,608 packets. Outputs matched
bit-for-bit across layouts and passed the NumPy comparison, including after
replacing both activations and weights.

### Packing BF16 projection weights on the host

SmolLM2 stores a projection as consecutive output channels, each containing K
BF16 weights. The AIE kernel consumes up to 32 channels at the same K position.
The runtime used to transpose one packet's worth of weights on every visit to
an output tile. A 51-row prefill has 13 groups of up to four output rows, so
it could read and rearrange the same weights 13 times in a single projection.

The host now packs all K positions for up to 32 adjacent channels together,
then copies contiguous slices of that panel into the usual packets. Each of
the two active tiles gets its own panel. The runtime visits every output row
group for those channels before moving to the next channels. Every output
element sees the same activations and weights in the original reduction order.
On the next projection call it reads the current weights again. The program
accepts mutable tensors, including weights changed in place between JIT replays.

The panel path requires dense transposed BF16 columns, one reduction axis and
multiple K packets. The packed payload per column group is capped at 256 KiB.
Split axes, padded column strides and larger groups use the general packet
packer. The temporary source and packed bytes live on the host. The NPU still
receives all active weights and performs all projection arithmetic.

Run the [17-token SmolLM2 comparison](#decode-attention-over-the-live-cache-prefix)
with grouped attention enabled in both processes. Vary `XDNA_BF16_PANELS=0`
or `1` and use a separate `--profile` file for each run. Add `--profile-packing` in a
second comparison to record source bytes, calls and host packing time for
each dense BF16 operand. The weight-panel timer includes reading and
transposing the source. Later panel-to-packet copies appear in program wall
time. `source_bytes` counts repeated source reads, so it can exceed the size
of the model weights.

On the 17-token SmolLM2 prompt, each layout generated the same eight tokens.
All 49,152 logits per step passed the CPU comparison at `rtol=2e-4, atol=2e-4`,
with a largest absolute difference of 0.00004673. The ordinary profile
produced the following timings in one fresh process per layout.

| Raw XDNA, three-term BF16 | Packet transpose | Reusable host panel |
| --- | ---: | ---: |
| Prefill wall time, 17 tokens | 53.31 s | 41.45 s |
| Decode wall time, median of five warm replays | 6.20 s/token | 6.10 s/token |
| Warm replay range | 6.06–6.75 s | 6.04–6.44 s |
| Time in 211 projections, warm median | 3.41 s | 3.11 s |
| Projection submissions per warm replay | 1,458 | 1,458 |

Prefill includes setup or compilation needed by its process. The decode ranges
overlap. A single-token step has three activation rows that already fit in one
row group, which limits opportunities to reuse weights across row groups.

Repeating the comparison in reverse order with `--profile-packing` gave these
source measurements. All eight CPU checks passed in each diagnostic run.

| BF16 weight preparation | Packet transpose | Reusable host panel |
| --- | ---: | ---: |
| Prefill source bytes | 2,816,999,424 | 268,959,744 |
| Prefill packing calls | 229,248 | 6,396 |
| Prefill packing time | 14.43 s | 0.93 s |
| Source bytes per decode token | 268,959,744 | 268,959,744 |
| Packing calls per decode token | 21,888 | 6,396 |
| Decode packing time, warm median | 1.41 s | 0.86 s |

Activation packing took 0.14 s per warm replay in both modes. The diagnostic
timers measure host preparation. DMA traffic and NPU execution are reflected
in the full-program timings.

### Direct DMA for dense BF16 matmuls

For `A[M,K]` and weights stored contiguously as `W[N,K]`, the XDNA renderer can
lower `a.float().matmul(w.float().T, dtype=dtypes.float32)` to one hardware
submission. The compiler recognizes widened BF16 loads, FP32 reduction, contiguous
rows, and a single K axis. Its current static bounds are M=1–4, N=32–1,536 in
steps of 32, and K=192–1,536 in steps of 192. Other layouts and larger shapes
continue through the existing renderer. The model and its layer names play no
part in selection. [Layout and signature checks](../../tinygrad/renderer/xdna_gemm.py)

The shim reads pairs of BF16 weights from their original buffer. The memory tile
streams those pairs across 32 output channels, and two register shuffles on the
compute tile separate the even and odd K values. The core accumulates in K order
and the shim writes the FP32 rows to the GEMM output buffer. Aligned XDNA buffer
views retain their driver handle and byte offset. Imported host pointers and
views between four-byte boundaries use temporary aligned buffers. Every invocation
reads the current input bytes. When the memory planner puts disjoint tensors in
one allocation, the command carries each tensor address, the driver reserves
the backing buffer once, and cache sync requests cover each accessed byte range.
The Nix shell supplies Peano and MLIR-AIE at build
time and Python submits the compiled program through `amdxdna`. [Generated tile and DMA program](../../tinygrad/renderer/xdna_direct.py) · [Raw runtime](../../tinygrad/runtime/ops_xdna.py)

Run `nix develop -c python -m extra.xdna.direct_gemm_bench --pairs 5 --output /tmp/xdna-direct-gemm.json`
for the paired projection measurements. Each timed sample includes a warm TinyJit
replay and FP32 readback. An untimed replay checks the actual GEMM buffer handles
and offsets. A second replay changes both inputs at the same addresses. The
standalone graph also executes output processing after the GEMM.

| M × K × N | Two-core packet | One-core direct | GEMM submissions, packet → direct |
| --- | ---: | ---: | ---: |
| 3 × 576 × 192 | 4.12 ms | 1.68 ms | 2 → 1 |
| 3 × 576 × 1,536 | 22.14 ms | 5.20 ms | 9 → 1 |
| 3 × 1,536 × 576 | 20.07 ms | 4.55 ms | 9 → 1 |

All five pairs produced bit-identical outputs in both modes, including after
the input changes. The largest absolute difference against NumPy was
`1.67e-6`. [Benchmark](../../extra/xdna/direct_gemm_bench.py)

For the model comparison, run the [eight-token SmolLM2 command](#decode-attention-over-the-live-cache-prefix)
in two fresh processes with `XDNA_DIRECT_GEMM=1` and `0` and separate profile
paths. The following measurements used the 17-token prompt, three-term BF16
projections, FP32 KV cache, and capacity 1,024. Direct DMA ran first on the
same Ryzen AI 5 340. Each process generated eight matching greedy tokens and
passed all 49,152 CPU logits at every step (`rtol=2e-4, atol=2e-4`). The
largest absolute difference was `4.673e-5` in both runs.

| SmolLM2-135M | Packet | Direct enabled |
| --- | ---: | ---: |
| Prefill, 17 tokens | 42.44 s | 42.38 s |
| Warm decode, five-token median | 6.34 s/token | 4.66 s/token |
| Warm decode range | 6.14–6.55 s | 4.53–4.77 s |
| Time in all dense projections, warm median | 3.19 s | 1.50 s |
| Projection driver submissions per decode token | 1,458 | 498 |
| All driver submissions per decode token | 3,792 | 2,832 |

The renderer selected direct DMA for 210 of 211 decode projections. The
49,152-channel vocabulary head accounted for the other 288 projection
submissions. The 17-token prefill used the packet path throughout. With direct
DMA enabled, generic kernels accounted for 2.07 s and 2,181 submissions per
warm token. The next useful profile is a breakdown of those kernels by
operation and launch count. [Phase profiler](../../examples/xdna_profile.py)

### Batching independent windows

Window kernels now stream up to sixteen packets through one DMA submission,
using the same tile arithmetic and the existing raw amdxdna interface. Each
packet includes an active word after the coordinate/end/base header. Unused
slots are zero-filled and skip the inner kernel, including kernels without
selected outer loops. The generated header allocation accounts for that word;
the compiler cache version changes with this packet contract. The generated
batch is capped by the maximum number of windows: a single-window kernel uses
one packet, while a six-window cache update uses six.

Packing ahead requires care: a writable parameter can read its earlier result,
and masked stores preserve old bytes from the staging envelope. Before packing
a window whose writable storage overlaps a pending window, the runtime submits
and scatters the earlier batch. Conservative byte spans include strided gaps.
This preserves sequential dependencies; disjoint windows can share a submission.
Separate overlapping writable parameter views remain rejected. Host transport
copies integer storage bits, preserving floating-point payloads without doing
tensor arithmetic on the CPU.

The tests exercise recurrence dependencies, masked stores, nonadjacent overlap,
strided and clipped buffers, changing symbolic positions, batch tails, byte
canaries, and a failed dispatch that must not scatter its output. Generated C
is also executed on the host to check that inactive packets do no inner work.

The [paired window benchmark](../../extra/xdna/window_bench.py) builds actual
renderer-generated attention reduction and cache-update kernels with identical
C arithmetic for batches of one and sixteen. It alternates measurement order,
checks every result against NumPy, and retests both paths after changing inputs
and a symbolic cache position at the same addresses. Build artifacts retain
payload hashes and compiler identity. Timing includes host packing, dispatch,
and readback; input reset and CPU verification are outside the timed interval.

```sh
python -m extra.xdna.window_bench                  # build only
python -m extra.xdna.window_bench --run            # three warmups, five paired samples
```

On this NPU, five paired samples after three warmups gave these median wall
times (including load, staging, synchronization, and readback):

| Kernel | Batch 1 | Batch 16 | Speed ratio | Submissions |
| --- | ---: | ---: | ---: | ---: |
| Attention value reduction, 9 heads × 64 channels × 1,024 tokens | 257.69 ms | 117.34 ms | 2.20× | 576 → 36 |
| Copy 17 tokens into a 1,024-position KV cache | 2.63 ms | 1.87 ms | 1.40× | 6 → 1 |

Attention's largest absolute error against NumPy was 0.00000477; cache copies
matched exactly, including untouched bytes. Changed inputs/positions and output
canaries passed in both modes. The benchmark deliberately compares batch 1/16;
the production renderer selects batch 6 for that small cache-update case.

The ordinary scalar SmolLM2 example also passed all four full-logit/token checks
at the unchanged `rtol=2e-4, atol=2e-4`, completing ` capital of Italy.`. Its
profiled JIT replay used 1,170 window submissions instead of the previous 17,760.
Window time fell from 6.447 s to 2.554 s, and total replay from 24.971 s to
21.205 s (1.18×). These model numbers are individual profiled runs; the paired
kernel measurements above provide the repeated comparison. Matrix arithmetic
and its 4,194 replay submissions are unchanged.

### Decode attention over the live cache prefix

For one generated token, each head takes a weighted sum of the cached values.
SmolLM2 has nine query heads and three KV heads. Query heads 0, 1 and 2 each
have their own scores and share the first KV head's values. At position 19,
each of their 64 output channels uses the first 20 scores and value rows.

The compiler recognizes a zero-initialized FP32 dot product with reduction
bound `position + 1`. It checks contiguous score and output indices, row-major
value strides and the bounds of both group base addresses across the whole cache.
One AIE tile accumulates up to 32 neighboring channels in the original token order.
Each input packet carries at most 64 scores and the corresponding value block.
The host reads the current position on each replay, packs just the live rows,
and copies completed channels from the compact output packet. Other loop layouts
continue through the ordinary renderer. [Compiler recognition](../../tinygrad/renderer/xdna_matvec.py)

At 20 tokens, one layer needs 18 packets (9 heads × 2 channel blocks) and two
raw driver submissions. At 1,024 tokens, each block needs 16 packets, for 18
submissions per layer. The previous window layout uses 36 submissions at both
lengths. A paired NPU test alternated both kernels after a warmup and measured
five calls per layout. Median wall times were 60.8 ms and 2.21 ms at 20 tokens
(74.7 ms and 2.25 ms on a second visit with fresh inputs), and 117.9 ms and
62.8 ms at 1,024. Across those cases, neighboring packet
boundaries, and input changes at the same addresses, the two NPU outputs
matched bit-for-bit. The independent NumPy check passed with NaNs in every
unused row. The long-prefix comparison measures this reduction in isolation.

To compare the complete model in the Nix shell, run both modes in fresh
processes. The profile records successful full-logit and greedy-token checks
per step, matvec calls, and raw submissions.

```sh
for mode in 0 1; do
  XDNA_MATVEC="$mode" python -m examples.xdna_llm --device XDNA \
    --model /tmp/smollm2-135m-instruct --linear-dtype bfloat16-residual \
    --max-context 1024 --kv-dtype float32 --verify --tokens 8 \
    --prompt 'Paris is the capital of France. Berlin is the capital of Germany. Rome is the' \
    --profile "/tmp/xdna-smollm2-matvec-$mode.json"
done
```

On this NPU the normal runner measured the following results for SmolLM2-135M.
Each mode used the same 17-token prompt, FP32 cache, three-term BF16 projections
and eight generated tokens. Both runs produced ` capital of Italy. Paris is the capital`.
All 49,152 logits at every step passed the CPU comparison at `rtol=2e-4, atol=2e-4`.
The maximum absolute difference was 0.00004673 in both runs.

| Warm decode on raw XDNA | Window kernel | Grouped matvec |
| --- | ---: | ---: |
| Wall time, median of five successive replays | 8.40 s/token | 6.26 s/token |
| Replay range | 7.62–8.64 s/token | 6.12–6.62 s/token |
| Attention-value submissions per token, 30 layers | 1,080 | 60 |
| All driver submissions per token | 4,812 | 3,792 |

A second comparison with per-program tracing measured 7.69 and 6.37 s/token
respectively, with the same submission counts. These comparisons cover short
decode histories. Prefill used the existing kernels. In the normal grouped
matvec run the median replay spent 0.098 s in the 30 attention-value programs,
3.42 s in the 211 dense projections, and 1.89 s in generic programs.

### Native BF16 inputs with FP32 accumulation

Explicit BF16 matrix operands can now use native AIE2P multiplication in the
normal backend. The matcher requires each BF16 load to widen to FP32 **before**
the multiplication, with an FP32 accumulator and output. FP32 operands are not
narrowed automatically. For example, from the Nix shell:

```python
from tinygrad import Tensor, dtypes

a = Tensor.randn(5, 129, device='XDNA').cast(dtypes.bfloat16).realize()
b = Tensor.randn(129, 67, device='XDNA').cast(dtypes.bfloat16).realize()
c = a.float().matmul(b.float(), dtype=dtypes.float32).realize()
```

Keep the widening casts fused with the product; explicitly realizing them first
creates FP32 input buffers. A BF16 product widened only after multiplication is
a different graph and does not match this specialization. Mixed input types and
BF16 output/accumulation also use the generic path. The pretrained LLM example
keeps FP32 as its default and offers both BF16 projection modes described
above. These isolated kernel benchmarks
do not measure full-model speed or accuracy.

The renderer preserves BF16 storage types through dtype lowering, representing
them as unsigned 16-bit words in generated C. Generic arithmetic widens to FP32
and explicitly rounds BF16 results. Widening preserves all storage bits;
narrowing follows Clang's manual ties-to-even conversion with NaN payload handling.
Unlike the previous unsupported-dtype emulation, BF16 widening preserves input
subnormals. Forced `EMULATED_DTYPES=bfloat16` retains the emulation path and
disables the typed GEMM match. FP16 emulation keeps its existing behavior.

The XDNA scheduling rule materializes transformed BF16 operands while retaining
their widening casts inside the matrix kernel. GEMM metadata validates two-byte
input storage and four-byte output storage; runtime signatures must agree with
the declared dtypes. Transport copies unsigned storage bits, including strided
and transposed inputs. No tensor arithmetic moves to the CPU, and no new host
runtime library is required. Peano's intrinsic headers are used at build time.

[AMD's arithmetic documentation](https://xilinx.github.io/aie_api/group__group__arithmetic.html)
distinguishes native BF16 multiplication from FP32 multiplication emulated with
BF16 operations. Native does not imply unrestricted IEEE behavior: the primitive
probe found subnormal product flushing and zero-sign differences. The generated
kernel therefore checks every active input before taking its 32-column vector
path. Each absolute BF16 word must lie within `0x2000..0x5f7f`, corresponding to
unbiased exponents -63 through 63. Products then range from the smallest normal
FP32 value to below its largest finite value, and two BF16 significands require
at most 16 product bits, fitting exactly in FP32.

The renderer selects K=192 for BF16 matrices with at least 32 columns and an
innermost reduction extent divisible by 192. Four activation rows, 32 weight
columns and the header fit in 13,888 bytes at that depth. Other shapes and
existing executables without a `tile_k` field use the original K limit of 64.

The compiler sizes the output FIFO for the FP32 accumulator tile. For one
token's three BF16 terms this takes 384 bytes (3 rows × 32 columns × 4 bytes).
The input FIFO still carries 13,504 bytes of operands and headers. The shim
DMA transfers 16 slots per full batch in each direction, with independent
slot sizes. Older binaries without `output_size` use their original stride.
The runtime requests whole-buffer synchronization around each submission.
It uses the existing 16 KiB output buffer for compact result batches, reducing
the requested output synchronization range from 256 KiB to 16 KiB.

Five alternating NPU runs per layout isolated the FIFO change by keeping the
256 KiB host output buffer, three-term activations and BF16 weights identical.
The median time for the 576-to-1,536 decode projection fell from 37.80 to
29.59 ms. The 49,152-column vocabulary head fell from 1.353 to 1.095 s.
Both layouts used the same packet counts and returned matching FP32 bits,
including after replacing the input activations.

For the original 64-deep layout, any active value outside the guard sends the
whole packet through scalar FP32 multiplication after bit-preserving widening.
The 192-deep layout first tries the same guard. On a miss with 32 columns, it
checks the 32 weights at each K position and each row's activation. A row
whose operands all pass uses vector products at that position. Other rows use
scalar products. Both layouts use scalar products for partial columns.
Padding does not participate in the check. Both paths preserve K order, use
separate multiplication and the existing FP32 adder, and share the same tile
accumulator across packets. This preserves scalar behavior across native/scalar
transitions; it does not establish that the existing hardware adder is IEEE-exact.

The [BF16 primitive probe](../../extra/xdna/bf16_probe.py) retains compiler commands,
assembly, payload hashes and numerical reports. A 273,072-case hardware sweep
included all BF16 bit patterns against selected partners, guard boundaries,
both signs, cancellation, ordered reductions and special initial accumulators.
All 136,412 admitted product/multiply-add cases and 136,392 admitted reductions
matched the scalar path bit for bit. The report separately retains expected
differences outside the guard: exit 2 denotes those diagnostics; exit 3 denotes
a failed guarded comparison.

```sh
python -m extra.xdna.bf16_probe --run --reuse --guard-sweep --modes default \
  --report /tmp/xdna-bf16-guard.json
python -m extra.xdna.bf16_bench --run
```

The [paired matrix benchmark](../../extra/xdna/bf16_bench.py) uses the production
compiler, signature validation and `_gemm` transport with identical BF16 inputs
and transposed B storage. After three warmups, five alternating pairs produced
these median wall times, including host staging, submission and readback:

| Matrix M/K/N | Scalar BF16 inputs | Guarded native BF16 | Speed ratio |
| --- | ---: | ---: | ---: |
| 1 / 576 / 1536 | 103.15 ms | 51.05 ms | 2.02× |
| 17 / 576 / 1536 | 1329.87 ms | 276.14 ms | 4.82× |
| 1 / 576 / 49152 | 3311.10 ms | 1595.35 ms | 2.08× |
| 5 / 129 / 67 | 5.112 ms | 2.543 ms | 2.01× |

Every ordinary sample passed the unchanged NumPy gate (`rtol=3e-4, atol=2e-4`),
and paired outputs matched bit for bit. Changed inputs at the same addresses,
input hashes and output canaries passed. A separate mixed exceptional-value
case crossed native, scalar and native K packets and partial-column tails;
all paired finite bits, zero/infinity signs and NaN classifications matched.
Its CPU comparison remains diagnostic because extreme cancellation depends on
reduction order and the existing scalar adder also has non-IEEE edge behavior.
These are matrix-kernel results, not full-model token rates.

The hardware regression suite additionally checks all 65,536 BF16 widening
patterns, narrowing edge cases against CPU, transposed and partial matrices,
small-K output bounds, and fresh-input JIT replay with intervening payload
switches. Host tests cover generic BF16 operations, dtype/signature rejection,
forced emulation, the guard boundaries and split-K transport across batches.
The checkpoint passed 129 tests and 302 subtests with real NPU execution enabled,
plus mypy and repository/diagnostic-tool Ruff checks.

### Experimental vector comparisons

These tools are isolated from the normal renderer/runtime defaults:

```sh
# Build only unless --run is supplied. Exit 2 reports numerical differences.
python -m extra.xdna.fp32_probe --run --reuse --report /tmp/xdna-fp32.json
# Same host packing and DMA geometry, three warmups and five timed pairs.
python -m extra.xdna.vector_bench --run
# The model experiment always enables full-logit CPU verification.
python -m extra.xdna.vector_llm --run --model /tmp/smollm2-135m-instruct \
  --tokens 4 --max-context 1024 --kv-dtype float32 --profile /tmp/xdna-vector-model.json \
  --manifest /tmp/xdna-vector-manifest.json \
  --prompt 'Paris is the capital of France. Berlin is the capital of Germany. Rome is the'
```

The [primitive probe](../../extra/xdna/fp32_probe.py) and its
[tile code](../../extra/xdna/fp32_probe.cpp) compare 10,279 triples: ordinary finite
values, random bit patterns, subnormals, exponent boundaries, cancellation,
infinities, NaNs, and signed zeros. It records input/output bits and compares both
paths against independently rounded host FP32. Signed-zero differences are counted;
different NaN payloads are reported separately from numerical mismatches. This
is an adversarial diagnostic set, not an estimate of a model's error rate.

On this NPU, safe vector multiplication differs even for ordinary finite inputs:
`0x3faf265d * 0x3f3b64f5` produces `0x3f803618`, while scalar multiplication
produces `0x3f803619` (one ULP). Some large finite inputs produce unexpected NaNs,
and some tiny nonzero results become zero. Testing default, convergent-even, and
floor rounding did not eliminate the differences. Scalar multiplication matched
host FP32 numerically across the dataset. However, **the existing scalar adder
also uses the hardware accumulator**: it matched vector addition but differed
from host IEEE addition in 1,089 diagnostic cases, including subnormal flushing
and cancellation. Model tolerance checks do not establish universal IEEE behavior.

The [matrix experiment](../../extra/xdna/vector_bench.py) preserves K order and uses
separate safe multiplication and addition across 32 output lanes. Partial-width
packets use scalar arithmetic; the vector accumulator is 64-byte aligned. Both
paths use identical packing and batch sizes. Five paired wall-time samples after
three warmups gave these medians on seeded normally distributed float32 inputs:

| Matrix dimensions M/K/N | Scalar | Vector candidate | Speed ratio |
| --- | ---: | ---: | ---: |
| 1 / 576 / 1536 | 0.1068 s | 0.0454 s | 2.35× |
| 16 / 576 / 1536 | 1.2588 s | 0.1992 s | 6.32× |
| 1 / 576 / 49152 | 3.5235 s | 1.3820 s | 2.55× |
| 5 / 129 / 67 | 0.00586 s | 0.00286 s | 2.05× |

All these matrix samples passed `rtol=3e-4, atol=2e-4` against NumPy. They are
raw GEMM program timings including host transport, not full-model token rates.
Source, toolchain/flags, PDI/instruction hashes, warmups, individual samples, and
CPU errors are retained in the artifact directory for reproduction.

The first full-model vector experiment did **not** pass the unchanged
`rtol=2e-4, atol=2e-4` gate: 48,941 of 49,152 prefill logits exceeded tolerance,
with maximum absolute error 0.5096, despite matching the next greedy token.
Its faster 49-second prefill is therefore not a validated model speedup.
The normal backend does not select this candidate. The explicit model wrapper
records failed validation and stops; no tolerance is widened to accept it.

Two controls then passed the same prefill gate with maximum logit error
0.00006962: a run using `XDNA_CONTEXT_CACHE=1` (91.99 s), and a diagnostic that
reran each matrix with scalar arithmetic before restoring the vector result.
All 211 paired matrix outputs were locally within tolerance (maximum absolute
difference 0.00001526). The extra execution/context changes altered the full-model
outcome, so the first failure cannot yet be attributed to accumulating FP32
rounding error. Context reuse, placement, and timing require further isolation.
These single-prefill controls do not establish verified vector decoding or a
production-safe default.

A control that waited for both input and output DMA also passed prefill. However,
a subsequent repeat of the original two-context path, without that extra wait,
passed all four model steps as well. Therefore neither extra waiting nor reducing
the context cache is established as a fix for the initial failure. The passing
repeat completed ` capital of Italy.` with these profiled wall times:

| Phase | Scalar | Experimental vector | Vector maximum logit error |
| --- | ---: | ---: | ---: |
| Prefill | 179.052 s | 41.610 s | 0.00006962 |
| First decode | 26.238 s | 16.901 s | 0.00004101 |
| JIT capture | 26.267 s | 16.164 s | 0.00006247 |
| JIT replay | 24.971 s | 15.262 s | 0.00004679 |

The repeat demonstrates a possible end-to-end benefit on this prompt, not reliable
accuracy across runs or inputs. The initial unexplained failure and independently
reproduced primitive numerical differences remain recorded. The vector path stays
an explicitly requested diagnostic experiment with mandatory CPU verification;
it is not selected by `DEV=XDNA` or by the ordinary LLM example.

A later eight-token rerun of the original unbatched two-context path passed all
logit/token checks, including five JIT replay steps. PDI/instruction/source/build
manifest hashes recorded before and after execution were unchanged. Rebuilding
with the original scratch builder also reproduced the retained binaries exactly;
its arithmetic source and compiler flags match the tracked builder. However,
the original failing run did not record binary hashes, and its artifact files
were subsequently rebuilt. This audit narrows the uncertainty without proving
what caused or fixed that failure. Passing model runs also do not remove the
independently reproduced primitive FP32 differences.

The optional `--manifest` now records hashes of the exact payload bytes selected
by the model wrapper, generated source, build fingerprint/commands, tool paths,
and model arguments. It updates before execution and retains a failed status if
validation raises, so a later rebuild need not erase the failed run's identity.

Combining the experimental vector GEMM with window batching passed another
eight-token run at the same full-logit/token gate. Both GEMM payload hashes
matched the recorded pre-batching baseline. Across the five JIT replay steps in
each run, median total time changed from 14.506 s to 9.318 s; median window time
changed from 6.161 s to 2.110 s, with 17,760 → 1,170 window submissions. The
largest logit error across either run was 0.00008679. These are before/after
model runs rather than alternating paired samples: GEMM time also varied from
7.137 s to 6.203 s despite unchanged GEMM payloads and submission counts. The
whole-model speed ratio therefore must not all be attributed to batching. The
paired window benchmark isolates that change more directly. This additional
passing run does not promote the vector candidate to the default backend.

### Checking compiled projections inside a model

The opt-in [compiled GEMM diagnostic](../../extra/xdna/verify_llm.py) checks the
actual programs invoked by the model, including TinyJit capture and replay.
It takes immutable copies of each GEMM's input storage, calls the original
program once, then copies its output. The existing device lock covers these
copies and execution. Independent NumPy views reconstruct logical matrices from
roles, bases, strides and nested reduction axes; they do not use the production
packet-packing code. BF16 values widen by shifting their storage bits into FP32.
Every matrix result must meet the existing `rtol=3e-4, atol=2e-4` tolerance.

```sh
python -m extra.xdna.verify_llm --run --model /tmp/smollm2-135m-instruct \
  --linear-dtype bfloat16 --tokens 8 --report /tmp/xdna-llm-verification.json
```

The generated token always comes from the NPU output. CPU verification never
replaces model values or adds operations to the captured graph. Both models
receive the same target-selected token prefix. Full-model logits still use the
unchanged `rtol=2e-4, atol=2e-4` check and exact greedy-token agreement. This
diagnostic records those failures and continues the token trace; the ordinary
example's `--verify` still stops at the first failure. KL divergence is descriptive
only and never overrides a failed comparison.

Each phase must observe 211 GEMMs for the pinned 30-block model. Reports retain
actual dtypes, input and compiled-payload hashes, coverage counts, and separate
matrix/full-model outcomes. A matrix mismatch or execution error stops immediately;
matrix mismatches also save the exact operands, output, metadata and executable
payloads in an NPZ capture. Capture/report write errors preserve the original
failure. Early EOS records only phases actually reached, so a short run cannot
claim replay coverage. Exit 2 denotes retained full-model failures; exit 0 requires
all observed matrix and full-model checks to pass.

This diagnostic assumes live runtime-owned buffers without concurrent external
mutation and static dense projection shapes. It checks the observed GEMMs and
their data transport using the actual input values at dispatch. The separate
full-logit comparison also covers the effects of grouped matvec, gather, window
and generic kernels on the model output. Diagnostic elapsed time includes CPU checking.

On the same 17-token SmolLM2 prompt, an eight-token BF16 run completed
` capital of Italy. Paris is the capital`. All **1,688 compiled BF16 GEMMs**
(211 per phase) passed, across nine distinct metadata/payload identities and
five decode replays. Every greedy token matched the CPU reference. All eight
strict full-logit checks still failed, with maximum absolute differences from
0.096865 to 0.202094; the tool exited 2 and retained `full_model_validation=failed`.
Observed KL(CPU || NPU) ranged from 0.00000226 to 0.00039340, with no KL pass
criterion. The largest absolute matrix difference was 0.005859 on a large-valued
output; every element met the fixed combined relative/absolute matrix tolerance.
These results extend projection checking to the actual model execution, while
leaving the unresolved full-model precision comparison visible.

## Validation and debugging

```sh
# ABI/contract tests; hardware test skips unless explicitly enabled
python -m pytest test/device/xdna -x -q -n12

# Includes real hardware execution; one worker owns all NPU cases, so allow ten minutes
TEST_TIMEOUT=600 RUN_XDNA=1 python -m pytest test/device/xdna -x -q -n12
DEV=CPU python -m pytest test/runtime/test_llm_hf.py test/null/test_llm_tokenizer.py -x -q -n12
python -m mypy tinygrad/
python -m ruff check .

# See generated source and dispatch timing
DEV=XDNA DEBUG=4 python -m examples.xdna --steps 1
```

Compilation failures include the tool's diagnostic. A context creation failure
means that arithmetic has not started. A command timeout requires investigating
DMA routing, locks, instruction arguments, or the compiled core; increasing the
timeout does not establish correctness. Use the existing
[VIZ guide](../../tinygrad/viz/README.md) to inspect scheduling and rewrites.

## Work toward LLM-scale execution

1. Validate longer populated pretrained sequences and chat templates beyond the
   current prompt tests. Extend cache capacity beyond 1,024 positions once the
   remaining reduction windows and memory costs are bounded.
2. Extend two-tile BF16 projections across more of the array and use native
   matrix instructions for BF16 and quantized integer accumulation.
3. Use strided DMA and double buffering to stream weights and activations while
   computing; reduce host packet copies.
4. Tune bounded configuration reuse and pipeline command submission while tracking
   buffer ownership through completion fences.
5. Expand numerical coverage and measure end-to-end model performance, memory
   consumption, and power against CPU/GPU implementations on the same machine.

The existing raw driver layer can support that work; the largest remaining part
is compiler scheduling and memory movement.

The cache follows the [Linux v7.3 context implementation](https://github.com/torvalds/linux/blob/v7.3/drivers/accel/amdxdna/aie2_ctx.c):
idle contexts on one fd share ordinary argument BOs and the client heap, while
each entry owns its command/instruction/PDI BOs and completion timeline.
The [PDI configuration path](https://github.com/torvalds/linux/blob/v7.3/drivers/accel/amdxdna/aie2_message.c)
re-resolves saved GEM handles during recovery, so PDI storage must outlive its
context. Retained contexts also consume partition resources and QoS votes. The
hardware test alternates three distinct programs through two cache entries, using
changed inputs and shared argument BOs, and checks both repeated eviction and DMA
canaries. Unit tests inject lifecycle failures and check independent completion
timelines. Physical placement and firmware preemption are chosen by the driver;
these tests do not establish arbitrary SRAM retention across context switches.

## Primary references

- [Linux amdxdna documentation](https://docs.kernel.org/accel/amdxdna/index.html)
- [Linux amdxdna UAPI](https://github.com/torvalds/linux/blob/master/include/uapi/drm/amdxdna_accel.h)
- [DRM synchronization UAPI](https://github.com/torvalds/linux/blob/master/include/uapi/drm/drm.h)
- [AMD's maintained driver](https://github.com/amd/xdna-driver)
- [HRX device buffer mapping](https://github.com/ROCm/hrx-system/blob/main/libamdf/src/xdna/umd/drm/buffer.c)
- [MLIR-AIE 1.4.5](https://github.com/Xilinx/mlir-aie/releases/tag/v1.4.5)
- [Peano / LLVM-AIE](https://github.com/Xilinx/llvm-aie)
