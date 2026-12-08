# XDNA measurements and checkpoints

## SmolLM2 baseline at `4752c15a6`

`HuggingFaceTB/SmolLM2-135M-Instruct` revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` ran all 30 layers and the output head on the NPU. The reference used the same precision on tinygrad CPU. Three BF16 activation terms shared the projection weights, with FP32 accumulation and a float32 KV cache. [Model runner](../examples/xdna_llm.py)

| Checkpoint | Measured result on this machine |
| --- | --- |
| `8e3e9423c` → `86a8eb515` | Pretrained generation reached a 1,024-position cache capacity. The eight-token timings below use a 17-token prompt. [Model execution](../docs/developer/xdna.md#pretrained-model-execution) |
| `d198acf7e` → `025ef4754` → `2c48b99f7` | Three-term BF16 projections gained deeper tiles, compact result transfers, then two-tile execution. The matched one- and two-tile runs measured 10.14 and 8.16 s/token over five warm replays. [Projection comparison](../docs/developer/xdna.md#two-compute-tiles-per-bf16-projection) |
| `4752c15a6` | The window and grouped-attention runs measured 8.40 and 6.26 s/token over five warm replays each. Total submissions per decode token fell from 4,812 to 3,792. All eight greedy tokens and all 49,152 logits per step passed at `rtol=2e-4, atol=2e-4`. Maximum absolute error was 0.00004673. [Attention comparison](../docs/developer/xdna.md#decode-attention-over-the-live-cache-prefix) |

The 1,024-populated-position check timed one attention-value reduction at 117.9 ms with the window kernel and 62.8 ms with grouped matvec. The two outputs matched bit-for-bit. Full-model throughput at that sequence length remains a separate measurement. FastFlowLM's user-reported 9B speed covers a different model and runtime. [Kernel measurements](../docs/developer/xdna.md#decode-attention-over-the-live-cache-prefix)

## Reproduce the short decode

From the repository root, enter `nix develop` and run the following on the NPU machine. With no local checkpoint path the runner fetches its pinned, hash-checked files. To reuse an existing copy, add `--model /path/to/SmolLM2-135M-Instruct`.

```sh
python -m examples.xdna --probe
python -m examples.xdna_llm --device XDNA --linear-dtype bfloat16-residual \
  --kv-dtype float32 --max-context 1024 --tokens 8 --verify \
  --prompt 'Paris is the capital of France. Berlin is the capital of Germany. Rome is the' \
  --profile /tmp/xdna-smollm2.json
```

For the window control, launch a fresh process with `XDNA_MATVEC=0` and a separate output path. The profile labels prefill, eager decode, JIT capture and the five warm replays. Compare median `decode_replay.wall_s` values from these eight-token runs. CPU comparisons execute outside the timed phases. [Profiler](../examples/xdna_profile.py)

```sh
TEST_TIMEOUT=600 RUN_XDNA=1 python -m pytest test/device/xdna -q -n12
python -m mypy tinygrad/
python -m ruff check .
```

## Remaining cost at this checkpoint

The median warm replay spent 3.42 s in 211 dense projections and 1.89 s in generic programs. Projection time outside raw context loads and submissions included about 1.57 s of host work. Measure the weight copies separately from activation copies and dispatch before choosing a packing optimization. Any reuse across calls must account for modified weights, views and address reuse. [Performance breakdown](../docs/developer/xdna.md#decode-attention-over-the-live-cache-prefix) · [Packing and dispatch](../tinygrad/runtime/ops_xdna.py)

The follow-up at `5302042dc` measured these copies and introduced bounded weight panels. [Weight-packing results](xdna-weight-packing.md)

The direct BF16 matmul checkpoint reduced the five-token warm median from 6.34 to 4.66 s/token. Set `XDNA_DIRECT_GEMM=0` when reproducing the earlier packet-era controls. [Direct matmul and reproduction](xdna-direct-gemm.md)
