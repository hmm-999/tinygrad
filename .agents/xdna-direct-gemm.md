# Compiling a direct BF16 matmul for XDNA2 at `016b0c16c`

An ordinary tinygrad `Tensor.matmul` with widened BF16 inputs and FP32 accumulation reaches a one-column AIE2P schedule. The matcher uses tensor strides, dimensions, and buffer bounds. A compatible projection in another model uses the same generated program. [Matcher](../tinygrad/renderer/xdna_gemm.py) · [Tile code and DMA descriptors](../tinygrad/renderer/xdna_direct.py)

The shim reads the activation once and streams weights from their original channel-major layout. The memory tile reorders pairs of BF16 values for 32 channels. The compute tile uses register shuffles to split the pairs, checks the native multiplier's safe exponent range, and accumulates in K order. A separate output stream writes FP32 results to the GEMM destination. Tile code and the DMA design both participate in the compiler cache key. [Vendor example and bridge comparison](xdna-upstream.md)

## Shared allocations and cache coherence

The model's memory planner can put separate activation and output tensors in one BO. The ERT command needs both positional device addresses and the raw Linux submission needs one reservation per GEM handle. Submitting the same handle twice produced `EALREADY` at the first decode step. Aligned tensor views retain their owned BO, logical size and byte offset. Imported pointers and halfword-aligned BF16 views use temporary aligned buffers with fresh copies. The regression covers shared allocations with canaries, alternate CPU-backed output, exceptional BF16 inputs and subsequent writes at the same addresses. [Raw dispatch](../tinygrad/runtime/support/xdna.py) · [Hardware regression](../test/device/xdna/test_xdna.py)

The sync ioctl receives each tensor's offset and logical byte length before and after the command. On this machine's CachyOS kernel, the mapped path flushes the cache lines intersecting that range. If its kernel mapping fails and pages are available, the driver can flush the full BO. The userspace byte count alone does not measure bus traffic. [Kernel BO flush](https://github.com/CachyOS/linux/blob/cachyos-7.3.4-1/drivers/accel/amdxdna/amdxdna_gem.c#L1245-L1269) · [Kernel sync ioctl](https://github.com/CachyOS/linux/blob/cachyos-7.3.4-1/drivers/accel/amdxdna/amdxdna_gem.c#L1320-L1341)

## Measured model

On the 17-token SmolLM2-135M comparison prompt, both paths generated the same eight tokens and all 49,152 logits passed the CPU tolerance at every step. The five warm token times were 6.55, 6.14, 6.37, 6.34 and 6.34 seconds on the control and 4.70, 4.60, 4.77, 4.53 and 4.66 seconds with direct DMA. The renderer selected 210 of the 211 decode projections. The 49,152-channel vocabulary head used 288 packet submissions. Prefill used the packet path throughout. At the new median, generic kernels still take about 2.07 seconds per token. [Profile and benchmark definitions](../docs/developer/xdna.md#direct-dma-for-dense-bf16-matmuls)

The default renderer also passed four full-logit and greedy-token comparisons for `The capital of Japan is` at cache capacity 64. Each of the three decode steps used 210 direct GEMMs.

## Repeat on the Ryzen AI 5 340

```sh
nix develop -c python -m extra.xdna.direct_gemm_bench --pairs 5 --output /tmp/xdna-direct-gemm.json
```

The benchmark alternates two fresh processes per pair with the same input seed and checks FP32 readback, actual GEMM buffer identities, logical ranges, and changed inputs. Its JSON separates projection submissions from total graph submissions, including output processing. [Benchmark](../extra/xdna/direct_gemm_bench.py)

For generation, use the [eight-token model command](xdna-measurements.md#reproduce-the-short-decode) in two fresh processes. Change `XDNA_DIRECT_GEMM` between 1 and 0 and use distinct JSON profile paths. The profiler records the compiler option in the run configuration and counts actual direct GEMMs in each phase. [Measured timings and selection bounds](../docs/developer/xdna.md#direct-dma-for-dense-bf16-matmuls)
