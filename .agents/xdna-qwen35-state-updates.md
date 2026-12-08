# In-place Qwen3.5 recurrence and four-tile decode

The full Qwen3.5-2B text runner generated ` Paris.` for `The capital of France is`. Both output vectors of 248,320 FP32 scores were bit-identical to the signed baseline. All 24 blocks passed the two-token FP64 state check. The output digests, per-layer maximum errors, warm state errors and cleared-KV control matched the earlier record. [Timings and digests](xdna-qwen35-state-updates.json) · [Prior end-to-end and FLM comparison](xdna-qwen35-generation.md)

| Warm generation on the physical NPU | Before | After |
| --- | ---: | ---: |
| Five prompt tokens to the first output | 30.067 s | 20.188 s |
| Decoder for the subsequent token | 5.744 s | 3.971 s |
| Vocabulary projection and readback, per output | 1.217 s | 0.375 s |
| Complete subsequent token, including selection | 6.958 s | 4.346 s |
| Subsequent tokens per second | 0.144 | 0.230 |

The baseline is revision `0dc4a35d8`, with two warm requests after one initial request. The optimized result uses three warm requests following one initial request. Both runs requested the same five input IDs, two outputs and eight context slots. They ran in separate processes with the same checkpoint, compiler environment and context-cache capacity. Each warm request contributes one subsequent decode interval. The head row pools both output positions. The measured end-to-end speedup is 1.60×. The earlier matched FLM measurement was 28.00 ms per subsequent token (35.72 tokens/s). FLM uses BF16 intermediates and allocates at least 4,096 slots. See the earlier comparison for all FLM trials and its raw prompt harness.

## Where the time went

| Two consecutive tokens through block 0 | Pair median, five warm samples | Raw submissions |
| --- | ---: | ---: |
| Separate state plus copy, one tile | 568.82 ms | 400 |
| In-place state, one tile | 466.78 ms | 140 |
| In-place state, four tiles | 363.10 ms | 140 |

Originally, the fused update produced a new matrix and a separate 262,144-element assignment copied it into the persistent state. The baseline audit measured 260 submissions and 106.96 ms for these two copies. The new tinygrad program declares the state as both input and output, binds its buffer and byte offset to two DMA ports, and returns the attention readout after the write. Each destination strip is produced after its matching input strip has been consumed. Views sharing exactly the same driver buffer and range synchronize once in each direction. Distinct views retain their own synchronization ranges. The functional `delta_step` API still returns a separate state by default. [Tensor operation](../tinygrad/renderer/xdna_delta.py) · [Model dispatch](../tinygrad/llm/model.py) · [Raw buffer handling](../tinygrad/runtime/ops_xdna.py)

With four tiles in one column, each tile computes adjacent rows in the original FP32 feature order. Neighboring tiles join their updated state strips in SRAM. This leaves room for the readout on the return path. Guarded tests used identical initial bytes and six consecutive updates with changing controls, partial resets, full resets and NaNs in the history being reset. All state and output digests agreed across the four combinations of tile count and state storage. The isolated in-place update median was 72.91 ms on one tile and 19.84 ms on four. [DMA design](../tinygrad/renderer/xdna_delta_design.py) · [Hardware regression](../test/device/xdna/test_xdna.py)

Across 18 recurrent layers, eliminating those assignments removed 4,680 submissions from the two-token decoder replay (7,884 down to 3,204). Its warm median fell from 11.588 s to 8.065 s. This timing includes both final activation readbacks and ends before vocabulary projection.

The Q8 output head now distributes eligible packed vector projections over four tiles. All tiles accumulate their own rows in the original order. The 2,048-row shard fell from 10.67 ms to 3.26 ms, and the 512-row tail from 3.11 ms to 1.38 ms. One- and four-tile outputs were bit-identical for both real shards and a changed activation written at the same address. Vector shards with uneven four-tile row counts and the default scalar implementation use one tile. [Packed Q8 projection](../tinygrad/renderer/xdna_q8.py) · [Packed DMA layout](../tinygrad/renderer/xdna_q4k_design.py)

## Reproduce

Use the pinned Nix development shell, the installed FLM Qwen3.5-2B-NPU2 checkpoint and adjacent tokenizer files. Its SHA-256 is recorded in both generation reports. The first three commands isolate state allocation and core count. The generation commands check every vocabulary score against an independent FP64 forward.

```sh
export OPENBLAS_NUM_THREADS=2 XDNA_CONTEXT_CACHE=2
XDNA_DELTA_INPLACE=0 XDNA_DELTA_CORES=1 python -m extra.xdna.qwen35_block_bench --repeats 5 --output /tmp/block-copy.json
XDNA_DELTA_INPLACE=1 XDNA_DELTA_CORES=1 python -m extra.xdna.qwen35_block_bench --repeats 5 --output /tmp/block-one.json
python -m extra.xdna.qwen35_block_bench --repeats 5 --output /tmp/block-four.json
python -m extra.xdna.qwen35_prefix_bench --depth 24 --repeats 5 --output /tmp/qwen-prefix.json
XDNA_DELTA_INPLACE=0 XDNA_DELTA_CORES=1 XDNA_Q8_CORES=1 python -m extra.xdna.qwen35_decode --repeats 3 --verify --output /tmp/qwen-before.json
python -m extra.xdna.qwen35_decode --repeats 4 --verify --output /tmp/qwen-after.json
```

## Consecutive decode at 16 context slots

A second prompt, `The first ten positive integers are`, exercised the same stored state and KV buffers across 8 generated tokens. The continuation was ` 1, 2, 3`. After one initial request the next replay had 7 subsequent-token intervals, with a median of 4.494 s and a range of 4.434–4.534 s. Every greedy selection agreed with the independent FP64 forward. Across all 1,986,560 vocabulary scores, the maximum absolute error was 0.000704. The matched before/after comparison above uses the original five-token prompt and eight context slots. [Token IDs, per-step timings and digests](xdna-qwen35-state-updates.json)

```sh
OPENBLAS_NUM_THREADS=2 XDNA_CONTEXT_CACHE=2 python -m extra.xdna.qwen35_decode --prompt 'The first ten positive integers are' --context 16 --max-new-tokens 8 --repeats 2 --verify --output /tmp/qwen-eight.json
```

## Remaining control-packing cost

Across the 24-block, two-token dispatch audit, generic programs took 2.16 s, windowed programs took 2.16 s, packed Q4_K projections took 2.10 s, the fused recurrence took 0.73 s and dense matrix products took 0.39 s.

The largest single program in the optimized first block's dispatch audit was `E_16_387`. Across the two-token pair it accounted for 32 submissions and 78.24 ms. It normalizes Q and K from per-head reductions and packs them with V, decay, beta and reset for the recurrent kernel. The generated two-dimensional loop stages a 3,904-float span of the Q/K/V source for each 64 output lanes. Seven windows cover a head, and the final three active lanes occupy a transfer whose reserved span reaches into the next head. The runtime flushes once per head. Extending read-only plane packing to preserve the outer head offset and the guarded last lanes is the next compiler experiment. The subsequent experiment measured this change in isolation and across the complete model. [Guarded row-packing results](xdna-qwen35-row-packing.md) [Planner](../tinygrad/renderer/xdna_window.py)
