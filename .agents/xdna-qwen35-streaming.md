# Direct pointwise DMA and batched affine kernels on XDNA

Qwen3.5-2B now streams eligible one-input kernels directly between existing device buffers and batches independent affine tiles for the multi-input feed-forward gate. The complete 24-layer two-token replay used 1,812 raw submissions, down from 2,664. Every checked layer output, recurrent state and KV cache check matched the previous revision. [Samples, hashes and errors](xdna-qwen35-streaming.json) · [Previous row-packing checkpoint](xdna-qwen35-row-packing.md)

| Ryzen AI 5 340 physical NPU, two cached contexts | Previous | New |
| --- | ---: | ---: |
| Time to first output, five prompt tokens | 17.715 s | 16.372 s |
| Subsequent token, same prompt | 3.838 s | 3.552 s |
| Subsequent tokens/s on that prompt | 0.261 | 0.282 |
| Seven subsequent-token intervals, second prompt | 4.040 s | 3.819 s |
| 24-layer two-token prefix before the vocabulary projection | 7.032 s | 6.619 s |
| Block 0, two tokens with final activations read back | 318.35 ms | 303.53 ms |
| Block 0 submissions for two tokens | 110 | 70 |

The five-token prompt was `The capital of France is` and its two outputs decoded to ` Paris.`. Each revision started a fresh process, loaded the same checkpoint and ran one initial request plus three warm requests. Each warm request contributed one subsequent-token interval. The new backend lowered median latency by 7.5%. In the 16-slot context run, `The first ten positive integers are` generated ` 1, 2, 3` in eight tokens. All ten full vocabulary vectors across both prompts matched their respective baseline digests bit for bit. All ten output IDs matched the independent FP64 reference. The longer generation and 24-layer prefix baselines come from the preceding saved benchmark. For block 0 the table pools 14 warm pairs per revision from two fresh processes in forward and reverse order. See the JSON for the spread and all samples. [Generation runner](../extra/xdna/qwen35_decode.py) · [Block benchmark](../extra/xdna/qwen35_block_bench.py)

## Where the saved time went

| Median ms per call with resident tensor buffers | Original affine path | Batched, two tiles | Direct, two tiles |
| --- | ---: | ---: | ---: |
| FFN sigmoid, 6,144 FP32 values | 7.404 | 4.342 | 3.116 |
| Gate × sigmoid × up, 6,144 products | 3.658 | 1.518 | — |
| Convolution history, 18,432 FP32 values | 4.679 | 1.441 | 0.591 |

These are the real generated kernels with synthetic inputs that changed between calls. There were 48 warm measurements per mode in balanced order, and 54 checked outputs per kernel including warmups. Timings include host staging, cache synchronization, submission and completion. The resident-buffer probe checked that the driver received the original buffer handles, with the tensor view offset added to the compiled slice offset. Guard regions and the sign bits of copied zeros were preserved. The report also records the earlier one-core and two-core packet comparison using host pointers.

A unary kernel qualifies when one bounded loop unconditionally writes one contiguous output from one contiguous input. Its lane index can locate elements, and all stored arithmetic must be independent of the global lane once the input value is known. The compiler partitions an exact number of FIFO objects between the compute tiles. Imported or unaligned views stage only the active bytes and publish staged outputs on successful completion. Independent one-dimensional kernels with more inputs can take the batched path. An odd last packet count leaves a slot inactive. The graph still computes and rounds the sigmoid before multiplying the gate. In a separate host experiment, deleting the explicit materialization changed 1,288 of 6,144 FP32 outputs because lowering converted a multiply by a rounded reciprocal into division. [Compiler matcher](../tinygrad/renderer/xdna_pointwise.py) · [Batched window planner](../tinygrad/renderer/xdna_window.py) · [Direct buffer binding](../tinygrad/runtime/ops_xdna.py)

## What the full decoder still spends time on

At cache capacity two, the 24-layer two-token audit recorded 132 context hits and 1,164 misses. Looking up or loading contexts took 1.334 s of the 6.634 s instrumented replay. Packed Q4_K projections accounted for 2.151 s across 300 calls. The timings include synchronous driver work. [Runtime profiler](../examples/xdna_profile.py)

Eight cached contexts helped the isolated block. Its median fell from 295.99 to 281.26 ms and misses fell from 48 to 42. Across all 24 layers, eight contexts produced 276 hits and 1,020 misses. Looking up or loading contexts took 1.231 s, and the uninstrumented two-token median fell from 6.619 to 6.491 s. Both cache capacities issued the same submissions and produced identical output digests and state errors.

On the five-token prompt, eight contexts brought warm time to first token down to 16.238 s. Subsequent-token latency was 3.585 s with eight contexts and 3.552 s with two, each the median of three warm requests. We kept the two-context default. The next candidate is the packed Q4_K projection. Synchronization, submission and completion for those kernels took 1.856 s across two tokens at the default.

## Reproduce

Enter the pinned Nix development shell with the installed Qwen3.5-2B-NPU2 checkpoint. The following commands run the new default paths and check their outputs. Set `XDNA_POINTWISE=0 XDNA_AFFINE_BATCH=0` on the new revision to select the earlier dispatch paths. To repeat the cache experiment, set `XDNA_CONTEXT_CACHE=8` on the benchmark command.

```sh
export OPENBLAS_NUM_THREADS=2 XDNA_CONTEXT_CACHE=2
python -m extra.xdna.qwen35_block_bench --repeats 7 --output /tmp/qwen-block.json
python -m extra.xdna.qwen35_prefix_bench --depth 24 --repeats 5 --output /tmp/qwen-prefix.json
python -m extra.xdna.qwen35_decode --repeats 4 --verify --output /tmp/qwen-short.json
python -m extra.xdna.qwen35_decode --prompt 'The first ten positive integers are' --context 16 --max-new-tokens 8 --repeats 2 --verify --output /tmp/qwen-eight.json
```
