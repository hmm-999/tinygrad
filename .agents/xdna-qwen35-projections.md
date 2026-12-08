# Qwen3.5-2B decode projections on XDNA2

The fork executed two real Q4_K weight tensors from FLM's installed Qwen3.5-2B checkpoint through tinygrad's raw XDNA backend on the Ryzen AI 5 340. Each maps one 2,048-element activation to 6,144 FP32 outputs. At this checkpoint the experimental `q4k_gemv` Tensor operation accepts packed FLM tiles explicitly. Automatic model loading and the remaining transformer layers are still needed for a generation rate. [Tensor operation](../tinygrad/renderer/xdna_q4k.py) · [Full-model comparison](xdna-matched-models.md)

| Packed projection | Input | Compute cores | Median warm wall | Maximum absolute error against CPU |
| --- | --- | ---: | ---: | ---: |
| Block 0 MLP up | Seeded FP32 activation | 1 | 1,568.51 ms | 2.10e-6 |
| Block 0 MLP up | Identical activation and weights | 4 | 393.48 ms | 2.10e-6 |
| Block 0 fused linear-attention QKV | Reconstructed chat-start token activation | 4 | 393.25 ms | 1.20e-5 |

Each result includes synchronous TinyJit replay and FP32 readback. The benchmark audited one driver submission binding the original activation, packed weights and output buffer. One-core and four-core MLP outputs were bit-identical on all 6,144 channels. A one-hot input returned the corresponding weight column exactly. Editing a nibble pair in the same device allocation changed the expected outputs. Compilation, model loading, audits and the FP64 CPU oracle ran outside the five timed replays. [Samples and input/output hashes](xdna-qwen35-projections.json) · [Benchmark](../extra/xdna/q4k_projection_bench.py)

The vector kernel and complete feed-forward block were subsequently measured on the same checkpoint. The commands below select the scalar implementation to reproduce this first measurement. [Vector and full-MLP results](xdna-qwen35-mlp.md)

## Packed weights and scheduling

Each matrix contains 12,582,912 weights in 7,274,496 bytes. A 4,736-byte tile contains 32 output channels by 256 input features. The converter stores four-bit codes plus per-group byte factors and two per-row BF16 factors. One factor already includes the sign of the offset. The scalar core reconstructs 16 FP32 weight values per group, multiplies by the FP32 activation and accumulates in feature order. The full MLP weight tensor matched the pinned vendor reference after its BF16 output rounding. Our numerical oracle retains the FP32 decoded values and accumulates on CPU in FP64. [CPU decoder](../extra/xdna/q4k_weights.py) · [Tile kernel](../tinygrad/runtime/support/xdna_q4k.cpp) · [Pinned FLM packer](https://github.com/ROCm/FastFlowLM/blob/7ad6ebdabff0464e4bb6ff3b6c5bf964bf0f65a4/flm-dev-kit/FLM_Q4NX_Converter/q4nx/model_converter.py)

With four cores, the shim broadcasts the activation and the memory tile distributes neighboring groups of 32 output rows. Each core receives its own packed tiles through a double-buffered queue. The memory tile rejoins the outputs in channel order. The 3.99× improvement was measured with the same weight bytes, arithmetic and driver submission count. Sustained DRAM bandwidth and whole-model tokens/s remain unmeasured by this experiment. A next optimization is to vectorize across output channels while retaining the scalar implementation as a numerical reference. The feed-forward down projection also needs longer reductions, from 6,144 inputs to 2,048 outputs. [DMA design](../tinygrad/renderer/xdna_q4k_design.py)

For the attention case, token 248045 (`<|im_start|>`) uses the tied Q8_0 embedding in the installed checkpoint. The host reconstructed the embedding and first RMSNorm with the stored gain, then widened the BF16 result to FP32 for the packed NPU projection. An independent tinygrad CPU calculation matched every activation value for this token. FLM uses an on-tile reciprocal-square-root implementation, so a bitwise comparison with its internal activation would require an FLM trace. [Pinned FLM embedding lookup](https://github.com/ROCm/FastFlowLM/blob/7ad6ebdabff0464e4bb6ff3b6c5bf964bf0f65a4/flm-dev-kit/FLM_DLL/detail/qwen3_5vl_npu/embedding_q8_0.hpp)

## Dense BF16

The ordinary `Tensor.matmul` matcher now supports the 2,048 by 6,144 up projection in direct DMA mode. The compiler streams 64-deep tiles for this shape, retains the activation on the core and issues three groups of buffer descriptors inside one submission. The groups fit the hardware's six-bit repeat counter. [Matcher](../tinygrad/renderer/xdna_gemm.py) · [Dense DMA schedule](../tinygrad/renderer/xdna_direct.py)

Using seeded BF16 weights, five pairs of fresh processes compared direct DMA against the staged path. Single-row decode went from 571.52 ms to 18.68 ms. With three rows it went from 629.00 ms to 49.49 ms. Both modes produced identical FP32 bits on the original and changed inputs. Projection submissions fell from 384 to one. These paired controls time a projection and its readback. [Paired benchmark](../extra/xdna/direct_gemm_bench.py)

We also fetched the original Qwen BF16 up projection by byte range and ran the complete BF16Linear with the same seeded FP32 activation as the packed up projection. A single rounded activation took 23.45 ms. Three BF16 terms took 90.84 ms including the on-device split and final FP32 sum. Against the FP64 dot of the original FP32 input and BF16 weights, maximum error fell from 0.00237199 to 1.38553e-06. The two complete graphs used 6 and 34 submissions respectively. Each included a single direct projection. [Original checkpoint](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)

For that one activation, evaluating the stored BF16 and FLM four-bit weight matrices on CPU in FP64 gave an RMS output difference of 0.02723, or 7.29% of the BF16 output RMS. This measures the difference between the two published weight tensors for one vector. The hardware checks above compare each output to its own weight format. Dense BF16 benefits from native vector arithmetic here. The packed Q4_K kernel still performs scalar FP32 products in feature order.

## Reproduce

From the pinned Nix shell, run these commands on the Ryzen AI 5 340 with the installed Qwen3.5-2B FLM checkpoint. The default model path is `$HOME/.config/flm/models/Qwen3.5-2B-NPU2/model.q4nx`.

```sh
python -m extra.xdna.q4k_projection_bench --implementation scalar --cores 1 --output /tmp/qwen-up-one.json
python -m extra.xdna.q4k_projection_bench --implementation scalar --cores 4 --output /tmp/qwen-up-four.json
python -m extra.xdna.q4k_projection_bench --implementation scalar --projection qkv --output /tmp/qwen-qkv.json
python -m extra.xdna.direct_gemm_bench --case qwen35_up --case qwen35_up_residual --pairs 5 --output /tmp/qwen-bf16-control.json
```

The pinned 25,165,824-byte BF16 tensor has SHA-256 `e603e29e2effc8e110dca2d2b1d20a5b9fe399ef7d4c48c289a9febb95472f5e`. The benchmark verifies this digest. The HTTP range below includes both endpoints.

```sh
curl --fail --location --range 1109664784-1134830607 \
  'https://huggingface.co/Qwen/Qwen3.5-2B/resolve/15852e8c16360a2fea060d615a32b45270f8a8fc/model.safetensors-00001-of-00001.safetensors?range=1109664784-1134830607' \
  -o /tmp/qwen35-up.bf16
python -m extra.xdna.direct_gemm_bench --bf16-layer /tmp/qwen35-up.bf16 --pairs 5 --output /tmp/qwen-bf16-layer.json
```
