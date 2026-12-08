# How tinygrad uses the XDNA2 NPU

The tested Ryzen AI 5 340 exposes PCI `1022:17f0`, an eight-column AIE2P array with four compute rows per column. Linux exposes `/dev/accel/accel0` via the KMQ interface. Tensor arithmetic runs on the fixed compute tiles. A tile program and its routing configuration determine what the array does for each kernel. [Hardware and setup](../docs/developer/xdna.md#run-it)

| Stage | What happens |
| --- | --- |
| Compile | The renderer lowers tinygrad UOps to C. Peano compiles tile code and MLIR-AIE builds a PDI and DMA instructions. The Nix flake supplies the build tools. [Renderer](../tinygrad/renderer/xdna.py) · [Flake](../flake.nix) |
| Execute | Python uses `ctypes`, `ioctl` and `mmap` for buffers and hardware contexts. The runtime synchronizes buffers, submits `ERT_START_CU`, waits on the DRM timeline and checks completion. TinyJit invokes the same program interface on replay. [Device integration](../tinygrad/runtime/ops_xdna.py) · [Raw driver](../tinygrad/runtime/support/xdna.py) |
| Stream | Up to 16 packets share a driver submission. Each packet fits a 16 KiB tile budget. Eligible BF16 projections distribute neighboring output columns across two tiles. Grouped FP32 attention streams the populated value-cache prefix on one tile. [GEMM](../tinygrad/renderer/xdna_gemm.py) · [Grouped matvec](../tinygrad/renderer/xdna_matvec.py) |

Three kinds of state have different lifetimes. Compiled binaries can be reused across runs. The device keeps two hardware configurations by default, keyed by PDI, instructions and column count. Each model layer's KV cache holds values from earlier tokens in the same generation. None of these establishes that a tensor at a particular host address still contains the same weights. The runtime accepts changing inputs at reused addresses. [Context ownership](../docs/developer/xdna.md#reusing-hardware-contexts) · [Hardware regressions](../test/device/xdna/test_xdna.py)

The raw runtime owns its driver calls without XRT, HRX or FLM. FastFlowLM's pinned source shows another route to throughput through prepacked weights, multi-tile attention and grouped layer execution. Fusing or scheduling equivalent operations in the compiler can preserve tinygrad's normal tensor interface. [FastFlowLM source comparison](../docs/developer/xdna.md#what-fastflowlm-does)
