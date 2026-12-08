# Packing guarded rows on the XDNA NPU

The Qwen3.5-2B recurrent layers combine normalized query and key vectors with values, decay, beta, and reset into 16 rows of 387 FP32 values. The tinygrad window planner now checks which lanes each read can reach and copies just those spans into each row's packet. The control program in the real block dropped from 16 driver submissions to one per token. The 24-block prefix used 2,664 submissions for two tokens, down from 3,204. The output hashes and independent state checks matched the earlier run across all 24 layers. [Numerical results and samples](xdna-qwen35-row-packing.json) · [Prior recurrent-state and vocabulary optimization](xdna-qwen35-state-updates.md)

| Measured on the Ryzen AI 5 340 NPU | Before | After |
| --- | ---: | ---: |
| Isolated control pack, median of 48 warm calls | 40.95 ms | 2.89 ms |
| Control pack in block 0, two calls in one dispatch audit | 85.44 ms | 7.99 ms |
| Complete block 0, median of seven warm two-token replays | 384.21 ms | 305.99 ms |
| All 24 blocks, median of five warm two-token replays | 8.065 s | 7.032 s |
| Prompt to first token, median of three warm requests | 20.844 s | 17.537 s |
| Subsequent token including vocabulary and selection | 4.497 s | 3.816 s |
| Subsequent tokens per second | 0.222 | 0.262 |

The 24-block prefix baseline comes from the previous saved benchmark. The block and generation baselines were rerun for this comparison. The before and after generation runs each used one initial request followed by three warm requests, a five-token prompt and eight context slots. Each warm request yielded one subsequent-token interval. The median latency improvement was 15.1% (1.18× throughput). Both backend revisions returned ` Paris.` for `The capital of France is`. Both vocabulary vectors of 248,320 FP32 scores matched bit for bit across revisions and selected the same tokens as the independent CPU reference. The earlier FastFlowLM measurement for this input was 28.00 ms for the subsequent token, using BF16 intermediates and a larger allocated context. [Matched FastFlowLM method](xdna-qwen35-generation.md)

The second prompt, `The first ten positive integers are`, generated ` 1, 2, 3` in eight tokens with 16 context slots. All eight vocabulary vectors were bit-identical to the earlier build, and all greedy choices matched FP64. Across seven subsequent-token intervals in the warm repeat, the median was 4.040 s (range 3.955–4.163 s). The previous build measured 4.494 s on that same workload.

## Memory layout and correctness

At output lane 0–127 the real program reads Q, at 128–255 it reads K, and at 256–383 it reads V. The three remaining lanes supply scalars. The source stores the Q vectors for all heads in one bank, followed by the K bank and then V. Under the previous layout, each 64-lane window reserved a contiguous 3,904-float span of the Q/K/V buffer. The partial output window at the end of a row also overlapped the next row, forcing an early submission.

The compiler proves that each participating source address has the form `row * stride + lane + bias`. It unions the possible lane ranges over every load of that address and bounds the full transfer against the source allocation over every row. Unrecognized conditions keep their full lane range. Unproven geometry or a row exceeding the packet capacity uses the existing window planner. The real program's three packed input slices are each 128 floats. Its whole packet is 3,648 bytes, including inputs, output and aligned parameters. All 16 rows now fit one batch. Two compute tiles process eight packets apiece with the original FP32 operations. The host still submits directly through the raw driver. [Planner](../tinygrad/renderer/xdna_window.py) · [Packet compiler](../tinygrad/renderer/xdna.py) · [Runtime transfers](../tinygrad/runtime/ops_xdna.py)

For the isolated comparison, the same 578 UOps from the real block ran with synthetic operands at nonzero offsets, changed inputs, reset and continuing positions. Each timed call included host staging, submission and completion. Three configurations ran in symmetric order (old, compact one-tile, compact two-tile, then reverse) for 48 warm samples per configuration. The compact one-tile median was 3.74 ms. Each configuration produced the same hashes for all 24 inputs, preserved allocation guards and matched an independent FP64 calculation with worst absolute error 1.12e-7. The full-model runs used the installed checkpoint weights. [Physical regression](../test/device/xdna/test_xdna.py) · [Planner and ABI regressions](../test/device/xdna/test_xdna_window_segments.py)

## Reproduce

Use the pinned Nix development shell and the installed Qwen3.5-2B-NPU2 model. Run the commands in each recorded revision. The block report on the new revision includes counts and wall times by generated function name. Programs with the same name contribute to one total.

```sh
export OPENBLAS_NUM_THREADS=2 XDNA_CONTEXT_CACHE=2
python -m extra.xdna.qwen35_block_bench --repeats 7 --output /tmp/qwen-block.json
python -m extra.xdna.qwen35_prefix_bench --depth 24 --repeats 5 --output /tmp/qwen-prefix.json
python -m extra.xdna.qwen35_decode --repeats 4 --verify --output /tmp/qwen-short.json
python -m extra.xdna.qwen35_decode --prompt 'The first ten positive integers are' --context 16 --max-new-tokens 8 --repeats 2 --verify --output /tmp/qwen-eight.json
```

## Remaining feed-forward and history copies

The optimized block audit groups three different programs under `E_6144`. Inspection of the generated programs found that the four-tap convolution and SiLU already batch 14 windows in one submission per token. The two feed-forward programs use four submissions for the sigmoid and seven for multiplying it with the gate and up projections. A separate `E_18432` program copies convolution history in ten submissions.

In a host replay, the existing window planner grouped each of those last three programs into one submission and retained the numerical results and allocation guards across three seeded inputs per kernel. If these schedules carry over to the physical NPU, they would eliminate 36 of the remaining 110 submissions in the block's two-token replay. The next checkpoint measured all three kernels and the full model. [Direct streaming and batched affine results](xdna-qwen35-streaming.md)
