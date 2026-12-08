# Qwen3.5-2B greedy text generation on raw XDNA

The checkpoint-specific text runner executes tinygrad's 24 decoder blocks, final RMSNorm and tied vocabulary projection on the Ryzen AI 5 340 NPU. Given `The capital of France is`, it generated ` Paris.` (IDs 11751 and 13). The independent FP64 CPU implementation selected both IDs. The maximum absolute error across the vector run's 496,640 checked logits was 0.000304. The FP64 lead over the runner-up was 2.367 logits for ` Paris` and 0.974 for the period. [Runner](../extra/xdna/qwen35_decode.py) · [Independent complete forward](../extra/xdna/qwen35_decode_reference.py) · [Timings, output digests and per-layer errors](xdna-qwen35-generation.json)

Later measurements eliminated the recurrent-state copy and distributed the recurrent update and vocabulary head over four tiles. [Updated timings](xdna-qwen35-state-updates.md)

## Reproduce

Run inside the pinned Nix development shell with FLM's installed `Qwen3.5-2B-NPU2/model.q4nx` and its adjacent tokenizer files. The default input is a plain text completion. State restarts at position zero for each request. `--context` defaults to the greater of eight and the sequence capacity needed for the requested token budget. The reported run used eight slots and one sequence. The prompt's five IDs are 760, 6511, 314, 9338 and 369.

```sh
export OPENBLAS_NUM_THREADS=2 XDNA_CONTEXT_CACHE=2
python -m extra.xdna.qwen35_decode --prompt 'The capital of France is' --max-new-tokens 2 --repeats 3 --verify --output /tmp/qwen-vector.json
python -m extra.xdna.qwen35_decode --head scalar --max-new-tokens 2 --verify --output /tmp/qwen-scalar.json
python -m extra.xdna.qwen35_prefix_bench --depth 24 --repeats 3 --output /tmp/qwen-all-blocks.json
```

## What was timed

| Measurement | Time |
| --- | ---: |
| First token, warm five-token request | 30.056 s |
| Subsequent token, complete warm model | 6.932 s (0.144 tokens/s) |
| Subsequent token, decoder and input embedding | 5.712 s |
| Vocabulary projection per token, vector | 1.216 s |
| Vocabulary projection per token, scalar | 78.588 s |

Vector timings use the medians from requests two and three after warming the same loaded model. Each request starts with empty logical history. Each generated two tokens, giving one subsequent decode interval per request. Vocabulary medians include both output positions. The scalar baseline was one separate request with two projected outputs. Both use synchronous wall time including logit readback. Loading and independent CPU verification are recorded separately. Tinygrad currently processes prompt tokens one at a time. This is a short-context measurement.

## What runs where

The host tokenizes text, unpacks the one tied embedding row for each input token, and performs greedy selection over the returned FP32 logits. The raw backend dispatches the decoder and final head through Linux `amdxdna`. The 18 recurrent blocks retain FP32 convolution and gated-delta state. The six full-attention blocks use FP16 key/value caches. In the checkpoint the query and output gate for each full-attention layer are stored as two banks of heads. Moving intact groups of 32-row Q4_K tiles into per-head order preserves the weights and allows one query/gate projection. [Weight loader](../extra/xdna/qwen35_block_weights.py) · [FLM's pinned converter](https://github.com/ROCm/FastFlowLM/blob/7ad6ebdabff0464e4bb6ff3b6c5bf964bf0f65a4/flm-dev-kit/FLM_Q4NX_Converter/q4nx/models/qwen35.py)

The Q8_0 output matrix contains 248,320 × 2,048 weights. Each request reuses the same 121 packed 2,048-row buffers plus the final 512-row buffer. One tile computes 32 output lanes together. It multiplies signed byte codes by BF16 group scales and accumulates FP32 products in feature order. Chunks with extreme exponents take the scalar path. Six warm samples on the same first 2,048 rows had medians of 646.59 ms scalar and 11.00 ms vector, with maximum absolute errors of 5.02e-6 against FP64 for both. [Q8 tensor operation](../tinygrad/renderer/xdna_q8.py) · [Tile arithmetic](../tinygrad/runtime/support/xdna_q8_vector.cpp) · [Independent Q8 head](../extra/xdna/qwen35_logits_reference.py)

## Decoder checks

| Two consecutive chat tokens | Median warm pair | Raw submissions | Maximum absolute second-token output error |
| --- | ---: | ---: | ---: |
| Blocks 0–3 | 2.042 s | 1,314 | 2.46e-5 |
| Blocks 0–23 | 11.588 s | 7,884 | 3.14e-4 |

The prefix check ran `<|im_start|>` followed by `user`, compared every layer output, both persistent states in each recurrent block and every live K/V entry in each full-attention block. FP32 checks use `rtol=atol=2e-4`. The cache comparison allows one adjacent FP16 value plus that tolerance, since FP32 differences can place two correct projections on opposite sides of a rounding midpoint. Clearing only the first KV entry in block 23 changed the second output by 0.946 and matched the independently cleared reference. A complete pair issued 300 packed Q4_K projections and 36 fused recurrent updates. The same-position state assignment after each recurrence at this revision produced about 2,340 generic packets per token across 18 layers. [Prefix benchmark](../extra/xdna/qwen35_prefix_bench.py) · [State assignment measurement](xdna-qwen35-block.md)

## Matched FastFlowLM comparison

Both engines consumed the same five input IDs, returned 248,320 scores per step, and selected IDs 11751 and 13. The vendor comparison passes the IDs directly to FastFlowLM 1.0.14's `prefill` method and feeds the first greedy ID to `forward`. The ordinary FLM server renders a chat template around its input. The benchmark requests eight context slots in both engines. Tinygrad allocates eight and FLM raises the allocation to 4,096. Both start each trial at logical position zero and reach lengths five and six. [Compiled benchmark source](xdna-qwen35-flm.cpp) · [Vendor engine interface](https://github.com/ROCm/FastFlowLM/blob/7ad6ebdabff0464e4bb6ff3b6c5bf964bf0f65a4/flm-dev-kit/FLM_DLL/include/models/qwen3_5vl/qwen3_5vl_npu.hpp)

| Warm wall time including logit readback and greedy choice | Tinygrad XDNA | FastFlowLM |
| --- | ---: | ---: |
| Five prompt tokens to first output | 30.056 s | 396.07 ms |
| One subsequent output | 6.932 s | 28.00 ms |
| Subsequent tokens per second | 0.144 | 35.72 |

The FLM medians use five warm requests following one cold request. Tinygrad's warm decode interval was about 248× longer. These short sequences establish latency at one decode position. The checkpoint and input tokens match. Tinygrad retains FP32 intermediates with FP16 KV storage. FLM uses its own BF16 arithmetic and exposes BF16 logits. Maximum absolute differences from the same FP64 reference at the two steps were 0.000304 and 0.000159 for tinygrad, and 0.895 and 0.769 for FLM. Both sets of logits produced the same greedy answers on this prompt.

To rebuild the vendor comparison, set `FLM_SRC` to a checkout at `7ad6ebdabff0464e4bb6ff3b6c5bf964bf0f65a4`, `FLM_SDK` to the extracted HRX SDK directory from tag `fastflow-sdk-v0.1.0.dev202611100004`, and `LIBDRM_INCLUDE` to libdrm's development include directory. The measurement JSON records the SDK archive and harness digests. The generator only needs the project's normal Nix environment and the model files.

```sh
root="$(nix build --no-link --print-out-paths .#fastflowlm)/libexec/fastflowlm"
trial=$(mktemp -d)
g++ -std=c++23 -DFLM_USE_HRX=1 -O2 -march=znver4 -fopenmp -I "$LIBDRM_INCLUDE" \
  -I "$FLM_SRC/src/include" -I "$FLM_SDK/include/hrx" .agents/xdna-qwen35-flm.cpp \
  -L "$root/lib" -Wl,-rpath,"$root/lib" -lqwen3_5vl_npu -lq4_npu_eXpress -l:libhrx.so.0 -o "$trial/bench"
"$trial/bench" "$HOME/.config/flm/models/Qwen3.5-2B-NPU2" "$root" "$trial" 8 2 6
```

A driver-free compiler check of a 4,096-slot tinygrad full-attention layer lowered positions zero and one individually. With the position allowed to vary over the full 0–4,095 range, the per-head attention maximum reduction exceeded the window planner's current tiling coverage. Long-context support needs that graph checked on hardware once lowering succeeds.

## Integrated GPU milestone

The existing KFD/LLVM GPU and XDNA benchmark passed all six BF16-storage GEMM cases on both devices, including changed-input checks. For the transposed-weight 1 × 576 × 1,536 projection the five-replay median was 2.09 ms on the iGPU and 2.83 ms on the NPU. These measurements exercise dense matrix multiplication and have a separate entry in the raw results. [GEMM benchmark](../examples/xdna_bench.py)

```sh
OPENBLAS_NUM_THREADS=2 python -m examples.xdna_bench --device KFD+AMD:LLVM --input-dtype bfloat16 --warmup 3 --repeats 5
OPENBLAS_NUM_THREADS=2 python -m examples.xdna_bench --device XDNA --input-dtype bfloat16 --warmup 3 --repeats 5
```
