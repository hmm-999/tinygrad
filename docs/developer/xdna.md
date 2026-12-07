# Experimental AMD XDNA backend

`DEV=XDNA` runs generated tinygrad kernels on an AMD XDNA2 NPU through the Linux
`amdxdna` driver. The Python runtime uses `ctypes`, `fcntl.ioctl`, and memory
mapping. It does not load XRT, HRX, or FastFlowLM. The host still runs tinygrad's
scheduler, compilation, staging copies, and command submission.

This backend is experimental. It implements a general UOp renderer, compiler,
allocator, device, synchronous program execution, and TinyJit replay. It currently
uses one compute tile and has conservative memory and operation limits. It can
run the complete pretrained SmolLM2-135M-Instruct model with a short context,
including embedding lookup, all 30 transformer layers, and the vocabulary head.
This is a correctness milestone; scalar execution and synchronous staging remain
far too slow for interactive chat.

## Run it

The tested machine is a Ryzen AI 5 340, PCI `1022:17f0` revision `20`, with an
8-column / 4-compute-row AIE2P array and firmware `1.1.2.64`. Linux x86-64, an
existing `amdxdna` driver, and read/write access to `/dev/accel/accel0` are required.
The backend checks the PCI identity, array shape, and KMQ submission interface.
Other XDNA2 systems have not been validated.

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
python -m examples.xdna_llm --verify --tokens 4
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

`Tensor(..., device="XDNA")` selects the NPU explicitly. `XDNA:1` selects
`/dev/accel/accel1`. The backend does not silently move unsupported kernels to the
CPU. NumPy is used by the validation tests, not by the runtime.

## Follow a kernel through the code

1. [The renderer](../../tinygrad/renderer/xdna.py) receives tinygrad's lowered UOps
   and emits freestanding C for the AIE2P core. Existing tinygrad decomposition
   handles operations such as exp, log, and square root. Small C helpers cover
   truncation and float-to-64-bit-integer conversion missing from Peano's target.
2. Peano compiles that C to a tile object file. MLIR-AIE compiles an object-FIFO
   design connecting one shim tile to one compute tile. It emits a **PDI** and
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
  serialized, and failed or timed-out commands invalidate their context. Cleanup
  runs after tinygrad's final synchronization. Host timeline storage uses ordinary
  Python-owned memory so mapped-buffer destruction can inspect it after driver
  teardown. Reusing an opened device after
  `fork` is rejected before acquiring an inherited lock.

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

- Each invocation stages at most **16 KiB** of arguments per packet. Two FIFOs
  and an explicit **8 KiB stack** occupy tile data memory. Compiler stack reports
  conservatively bound generated frames, with 1 KiB reserved for support code.
  The linker also checks tile program-memory capacity.
- Automatic loop upcasting is disabled for XDNA's scalar path because duplicating
  transcendental expressions can overflow instruction memory. Explicit kernel
  options and beam-search candidates remain subject to the compiler's limits.
- Larger kernels can split a provably independent outer loop with nonnegative
  affine memory indices. Tested examples include 100,003-element pointwise work
  and reductions over 2,003 rows. Masked tails preserve untouched output bytes.
- Plain float32 matrix multiplication can stream both inputs and keep partial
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
  this is not direct device DMA from arbitrary embedding rows. Other large
  non-affine gathers, general multidimensional tiling, and other long reductions
  are unfinished. The conservative
  tiler raises `NotImplementedError` for these cases. An optimizer can flatten
  an otherwise simple matrix operation into a non-affine access pattern.
  Bounded non-affine accesses can retain their entire access window if that
  window fits the packet alongside the other arguments; grouped-query attention
  uses this for shared key/value heads.
- Float32 and integer arithmetic are supported within compiler/code-size limits.
  Float16 and bfloat16 use tinygrad's existing software decomposition and storage
  conversion, which flush subnormal values to zero. Float64 arithmetic is rejected.
  Out-of-range float-to-integer conversion has no specified result, as with the
  generated C casts.
- Overlapping writable parameter views are rejected because independently
  staged copies cannot preserve arbitrary aliasing dependencies.
- There is one live kernel context per device instance. Switching kernel
  configurations recreates it. Dispatch timing includes host synchronization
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
each packet occupies 8,512 bytes. The matrix streamer takes `48*9 = 432`
synchronous submissions. The 16-token projection takes 1,728 matrix submissions
of 9,280 bytes. Intermediate-buffer copies add separate submissions. This removes a
capacity limit; scalar arithmetic, repeated weight transfers, and submission
overhead still limit speed. The implementation does not yet use the NPU's matrix
instructions or other compute tiles.

## Transformer block validation

The block example uses width 576, feed-forward width 1536, nine query heads,
three key/value heads, and head dimension 64. It exercises RMSNorm, the query /
key / value projections, RoPE, causal grouped-query attention, output projection,
SwiGLU, and both residual additions through the normal model API.

Weights and activations are float32; the model's existing KV cache uses float16.
The test uses a **16-position cache**, compares every block output and cache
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

This validates one block with random weights and a short context. It does not
validate pretrained model quality, all layers together, embedding lookup, the
vocabulary projection, or longer contexts. The scalar single-tile implementation
also remains slow: block timings include host copies, compilation when needed,
and context switches, and must not be quoted as full-model generation speed.

## Pretrained model execution

[The full-model example](../../examples/xdna_llm.py) uses
[`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).
The loader maps ordinary dense Llama safetensors to tinygrad's existing model and
preserves the tied embedding/output weights. It explicitly rejects unsupported
RoPE scaling, quantization, sliding attention, and multi-device loading. Checkpoint
bfloat16 weights are widened once on the CPU to float32, then copied to the NPU.
Activations are float32 and KV storage is float16.

The default prompt is `The capital of France is`. The verified four-token
completion was ` Paris. Paris is`, with matching CPU and NPU greedy tokens at
every step. This covers prefill, decode, JIT capture, and replay. The measured
prefill took 152 seconds and the three decode steps took 89–90 seconds each,
including compilation when needed, staging, and readback.
These are full-model wall times, not compute-only measurements or FastFlowLM
performance. Warm compiler caches and host load affect subsequent runs.

At the current tile sizes, one-token decode requires 1,728 matrix submissions per
transformer layer and 13,824 for the vocabulary head: **65,664 synchronous matrix
submissions per token**, before copies and other operations. This explains why
supporting the model's shapes is only the first step. Larger matrix tiles, vector
instructions, and pipelined DMA/submission are needed to use the hardware well.

Full-model comparisons use `rtol=1e-3, atol=5e-3` and require identical greedy
tokens. In the initial run, maximum absolute logit differences were 0.00343 for
prefill and 0.00425 for decode. A diagnostic with float32 KV caches reduced the
prefill maximum to 0.000079, supporting accumulated cache-conversion differences
as the main cause. Half conversion uses rounding to nearest even and flushes
subnormals to zero; tiny differences entering the cache can also round to adjacent
half values. This tolerance is a regression bound for the tested execution,
not a model-quality guarantee for arbitrary prompts.

The example restricts the cache to **16 positions**, and the prompt plus decode
inputs must fit. It is a plain completion demonstration, not a full chat
interface or a long-context benchmark. Decode uses TinyJit with a symbolic cache
position. The first decode executes normally, the second captures, and subsequent
decodes replay the captured programs with updated inputs and positions.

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

## Validation and debugging

```sh
# ABI/contract tests; hardware test skips unless explicitly enabled
python -m pytest test/device/xdna -x -q -n12

# Includes real hardware execution; one worker owns the hardware test suite
RUN_XDNA=1 python -m pytest test/device/xdna -x -q -n12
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

1. Extend attention tiling to larger KV caches and prompts, then validate longer
   pretrained sequences and chat templates. The current full-model example
   establishes short-context execution only.
2. Map work to multiple compute tiles and use AIE vector/matrix instructions,
   especially bfloat16 and quantized integer accumulation.
3. Use strided DMA and double buffering to stream weights and activations while
   computing; reduce host packet copies.
4. Retain reusable configurations and pipeline command submission while tracking
   buffer ownership through completion fences.
5. Expand numerical coverage and measure end-to-end model performance, memory
   consumption, and power against CPU/GPU implementations on the same machine.

The existing raw driver layer can support that work; the largest remaining part
is compiler scheduling and memory movement.

## Primary references

- [Linux amdxdna documentation](https://docs.kernel.org/accel/amdxdna/index.html)
- [Linux amdxdna UAPI](https://github.com/torvalds/linux/blob/master/include/uapi/drm/amdxdna_accel.h)
- [DRM synchronization UAPI](https://github.com/torvalds/linux/blob/master/include/uapi/drm/drm.h)
- [AMD's maintained driver](https://github.com/amd/xdna-driver)
- [HRX device buffer mapping](https://github.com/ROCm/hrx-system/blob/main/libamdf/src/xdna/umd/drm/buffer.c)
- [MLIR-AIE 1.4.5](https://github.com/Xilinx/mlir-aie/releases/tag/v1.4.5)
- [Peano / LLVM-AIE](https://github.com/Xilinx/llvm-aie)
