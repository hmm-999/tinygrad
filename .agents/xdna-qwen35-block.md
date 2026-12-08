# Stateful Qwen3.5-2B block on raw XDNA

The first of the checkpoint's 24 decoder blocks runs through tinygrad on the Ryzen AI 5 340 NPU. Two consecutive chat tokens exercise both the four-tap causal convolution and gated-delta recurrence before the residual feed-forward network. The benchmark calls tinygrad's `GatedDeltaNetBlock` and verifies every output and saved state against an independent NumPy FP64 implementation. A full decode still needs the other 23 blocks, final normalization and vocabulary projection. [Block loader and runner](../extra/xdna/qwen35_block.py) · [Independent reference](../extra/xdna/qwen35_block_reference.py) · [Source fingerprints, timings and output hashes](xdna-qwen35-block.json)

## Weights and state

The two inputs are the checkpoint's tied Q8 embeddings of `<|im_start|>` and `user` (IDs 248045 and 846). The loader reconstructs the embeddings with the vendor's BF16 rounding and widens them to FP32. Six large projections per token stream 58,720,256 packed Q4_K weights. Alpha and beta each use 16 physical Q8 rows, expanded on the host at load time. Norm gains, signed decay factors, convolution taps and the step bias come from the same pinned checkpoint. Activations and both persistent states use FP32. [Checkpoint reader](../extra/xdna/qwen35_block_weights.py) · [Vendor recurrent block math](https://github.com/ROCm/FastFlowLM/blob/7ad6ebdabff0464e4bb6ff3b6c5bf964bf0f65a4/flm-dev-kit/FLM_DLL/detail/qwen3_5vl_npu/cpu_functions.hpp)

After token two, the largest absolute errors against FP64 were 3.16e-6 in the output, 1.11e-4 in the 3 × 6,144 convolution history and 1.20e-5 in the 16 × 128 × 128 recurrent state. The test checks every element with `rtol=atol=2e-4`. Clearing just the recurrent state after token one changed the next output by up to 0.0464. Clearing just the convolution history changed it by 0.9550. Both controls also matched independently recomputed reference results. [Correctness and reset checks](../extra/xdna/qwen35_block_bench.py)

## Two-token replay on the NPU

| Recurrent update | Convolution inputs | Median for both tokens | Raw submissions for both |
| --- | --- | ---: | ---: |
| Ordinary tinygrad ops | Original windows | 1,356.47 ms | 1,270 |
| Fused state update | Original windows | 1,149.11 ms | 1,166 |
| Ordinary tinygrad ops | Packed planes | 791.03 ms | 504 |
| Fused state update | Packed planes | 570.34 ms | 400 |

Each process warmed the captured decode step and timed five independent pairs starting at position zero. Baseline and final rows pool ten samples each from two fresh processes, with their order reversed in the second comparison. Intermediate rows use one process each. Both FP32 output readbacks are timed. Checkpoint loading, CPU verification, compilation, state readbacks and dispatch audits happen outside the samples. Every run used two cached NPU contexts. The speedup is 2.38× for this one block. Whole-model decode and FLM tokens/s require a separate measurement.

The fused kernel streams four rows of recurrent state at a time, producing both the updated matrix and the attention readout in one driver submission per token. The convolution lowered to ordinary pointwise code reading four widely separated runs of contiguous channels per input. The window planner proves these runs are disjoint and read-only, then packs a slice of each into the same transfer. For the 6,144-channel convolution, 14 windows fit in one submission per token, down from 384 submissions. Output digests were identical with and without packing for each recurrence implementation. [Gated-delta design](../tinygrad/renderer/xdna_delta_design.py) · [Window planner](../tinygrad/renderer/xdna_window.py) · [Dispatch and buffer binding](../tinygrad/runtime/ops_xdna.py)

## Reproduce

Run from this source tree inside the project's Nix shell with the installed `~/.config/flm/models/Qwen3.5-2B-NPU2/model.q4nx`. The benchmark checks the file digest before loading it. The CPU path predecodes the six Q4_K matrices and serves as a second accuracy control.

```sh
export OPENBLAS_NUM_THREADS=2 XDNA_CONTEXT_CACHE=2
python -m extra.xdna.qwen35_block_bench --repeats 5 --output /tmp/qwen-block-fused.json
XDNA_GATED_DELTA=0 python -m extra.xdna.qwen35_block_bench --repeats 5 --output /tmp/qwen-block-generic.json
python -m extra.xdna.qwen35_block_bench --device CPU --output /tmp/qwen-block-cpu.json
```

To reproduce the original window geometry, copy the benchmark and runtime to a temporary directory and restore the planner that preceded packed planes. Run the same two NPU commands from that copy. The renderer and runtime only use the new packing when the planner emits plane metadata.

```sh
scratch=$(mktemp -d)
cp -R tinygrad extra "$scratch/"
git show 67b5b6faaf886f44d8b70e4086fede1ea9946a7d:tinygrad/renderer/xdna_window.py > "$scratch/tinygrad/renderer/xdna_window.py"
cd "$scratch"
```

The subsequent model check reached all 24 blocks and the vocabulary head. [Greedy generation results](xdna-qwen35-generation.md)

The first four blocks exercise two kinds of persistent state. Blocks 1 and 2 reuse the recurrent architecture with their own weights and state. Block 3 adds full attention with its own key/value cache. A remaining performance target in block 0 is the separate 262,144-element state assignment after the fused update. The generic program splits that copy into 130 packets per token. [Model graph](../tinygrad/llm/model.py)
