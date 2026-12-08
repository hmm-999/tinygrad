# XDNA project notes

This fork runs tinygrad's LLM through the Linux `amdxdna` driver. The goal is faster, CPU-verified generation on the Ryzen AI 5 340. FastFlowLM provides a performance target. GPU comparisons are occasional milestones.

| Where to look | What it answers |
| --- | --- |
| [Backend design](xdna-design.md) | How a tensor operation reaches the NPU, what the runtime owns, and which limits matter when changing it. |
| [Measurements and checkpoints](xdna-measurements.md) | Which model, precision, prompt and timing produced each result, how to repeat it, and where time remains. |
| [Matched models on XDNA and FLM](xdna-matched-models.md) | Same-weight Qwen3 benchmark, CPU logit checks, model availability by precision, and the quantized SmolLM2 failure. |
| [Direct pointwise streaming and affine batches](xdna-qwen35-streaming.md) | Current decode timings, direct BO transfers, the precision check for FFN fusion and cache measurements. |
| [Guarded Q/K/V row packing](xdna-qwen35-row-packing.md) | Complete-model timing and a measured compiler optimization for masked, disjoint reads. |
| [In-place state and four-tile decode](xdna-qwen35-state-updates.md) | Recurrent-state update latency, state-copy removal and matched one/four-tile measurements. |
| [Qwen3.5-2B text generation](xdna-qwen35-generation.md) | How to generate with all 24 blocks and the packed vocabulary head, verify logits, and reproduce scalar/vector timings. |
| [Stateful Qwen3.5-2B block](xdna-qwen35-block.md) | Consecutive chat tokens, verified recurrent and convolution state, and the measured effect of fusion and input packing. |
| [Qwen3.5-2B feed-forward block](xdna-qwen35-mlp.md) | Packed vector kernel, complete gated MLP, CPU error and the measured cost of the program cache. |
| [Qwen3.5-2B projections](xdna-qwen35-projections.md) | How verified four-bit and BF16 projections run for the same real 2B layer, and which work still precedes full generation. |
| [BF16 weight packing](xdna-weight-packing.md) | Host source-byte counts, model timings, and the command to reproduce the packing comparison. |
| [IRON, the ONNX bridge and direct DMA](xdna-upstream.md) | Pinned source paths and the original raw three-buffer hardware probe. |
| [Direct BF16 matmul](xdna-direct-gemm.md) | How dense tensor operations bind driver buffers, how shared allocations work, and what changed in model decode. |
| [Developer guide](../docs/developer/xdna.md) | Detailed experiments, known accuracy failures, driver ABI details and source references. |
| [Repository instructions](../AGENTS.md) | Test, lint, typecheck and commit conventions. |

Keep timing records with their source revision, workload, correctness result and comparison mode. Temporary profiles can be regenerated from the commands in the measurements note.
