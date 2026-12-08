# Qwen3.5-2B block 0 feed-forward network on raw XDNA

Revision `4ee8e40e6` runs `down(silu(gate(x)) * up(x))` through tinygrad on the Ryzen AI 5 340. All three packed Q4_K projections and the elementwise gating execute on the NPU. The checkpoint supplies the actual 37,748,736 MLP weights. The input is a seeded FP32 test vector representing the post-attention activation of one token. Whole-model generation still needs the attention state updates, other blocks and output head. [MLP benchmark](../extra/xdna/q4k_mlp_bench.py) · [Samples, hashes and error measurements](xdna-qwen35-mlp.json)

| Warm synchronous measurement | Scalar | Vector |
| --- | ---: | ---: |
| Up projection, 2,048 → 6,144 | 393.47 ms | 6.63 ms |
| Down projection, 6,144 → 2,048 | 393.51 ms | 7.14 ms |
| Full feed-forward block, default two contexts | 1,194.06 ms | 30.95 ms |
| Full feed-forward block, three contexts | — | 27.23 ms |

Projection and scalar graph times are medians of five warm replays in one process. Vector MLP times pool two fresh processes of five replays per cache setting, in alternating order. Times include final FP32 readback. Input upload, JIT capture, compilation, CPU references and dispatch audits took place outside those samples. The default-cache speedup for the full MLP was 38.6×. Each graph submitted three projections and five packets for the elementwise calculation. The audit observed three context-cache misses per warm replay with capacity two and zero with capacity three. All four vector cache runs produced the same output digest. [Raw context cache](../tinygrad/runtime/support/xdna.py)

## Arithmetic and accuracy

The new kernel unpacks one four-bit weight code per output lane. It computes 32 channels in parallel, retains the feature accumulation order, and keeps the weights packed until the compute tile consumes them. The vector unit forms FP32 products from BF16 terms. Hardware arithmetic on ordinary inputs can differ from scalar FP32 in the last bits. A chunk whose exponents exceed the guarded vector range uses the original scalar path. Call `q4k_gemv(x,w,implementation='scalar')` to select it for an entire projection. The dense BF16 projection remains available through ordinary matmul. [Vector arithmetic](../tinygrad/runtime/support/xdna_q4k_vector.cpp) · [Scalar arithmetic](../tinygrad/runtime/support/xdna_q4k.cpp) · [Tensor operation](../tinygrad/renderer/xdna_q4k.py)

Every gate, up, gated product and down output passed the CPU FP64 reference. The maximum absolute error on the final vector output was 7.65e-7, and a second input written at the same NPU address gave 4.73e-7. In a direct scalar/vector comparison, 1,744 of 2,048 final FP32 values differed, with maximum absolute difference 6.71e-8. All three weight tensors also matched the vendor's reference dequantizer after BF16 rounding at every weight. FLM's own full-block intermediates were not captured in this experiment. [Host decoder](../extra/xdna/q4k_weights.py) · [Vendor reference](https://github.com/ROCm/FastFlowLM/blob/7ad6ebdabff0464e4bb6ff3b6c5bf964bf0f65a4/flm-dev-kit/FLM_Xclbin/Qwen3_8/dequant_mm/host/q4k_layout.hpp)

The longer down reduction holds the 6,144 FP32 activations in a 24 KiB FIFO. Its same-sized gate and up weight tensors each use eight K tiles per output group. Down uses 24 and produces one-third as many outputs. All three use four compute cores in one column and the same packed layout. [DMA geometry](../tinygrad/renderer/xdna_q4k_design.py)

## Attention-token projection

For block 0 QKV, the input reconstructed from token 248045 consists of BF16 values widened to FP32. Each 256-value chunk whose low 16 bits are all zero can omit the six products involving the activation's zero remainder. With the general vector kernel at `7dc04ff4c`, the median was 6.34 ms. With the specialization at `4ee8e40e6`, it was 4.91 ms with identical output bits. The earlier scalar run was 393.25 ms on the same projection and token. The next full-block check needs the convolution and recurrent attention state on consecutive tokens, then the post-attention normalization to drive this feed-forward block. [Token input and scalar baseline](xdna-qwen35-projections.md) · [tinygrad model implementation](../tinygrad/llm/model.py)

## Reproduce

Run in the pinned Nix shell with the installed FLM Qwen3.5-2B-NPU2 weight file. Each command selects one warmed experiment. For the cache experiment, alternate the two vector settings twice and use separate output paths for the second pair.

```sh
python -m extra.xdna.q4k_projection_bench --projection up --implementation scalar --output /tmp/qwen-up-scalar.json
python -m extra.xdna.q4k_projection_bench --projection up --output /tmp/qwen-up-vector.json
python -m extra.xdna.q4k_projection_bench --projection down --output /tmp/qwen-down-vector.json
python -m extra.xdna.q4k_projection_bench --projection qkv --output /tmp/qwen-qkv-vector.json
OPENBLAS_NUM_THREADS=2 XDNA_CONTEXT_CACHE=2 python -m extra.xdna.q4k_mlp_bench --implementation scalar --output /tmp/mlp-scalar.json
OPENBLAS_NUM_THREADS=2 XDNA_CONTEXT_CACHE=2 python -m extra.xdna.q4k_mlp_bench --compare-scalar --output /tmp/mlp-two.json
OPENBLAS_NUM_THREADS=2 XDNA_CONTEXT_CACHE=3 python -m extra.xdna.q4k_mlp_bench --output /tmp/mlp-three.json
```
