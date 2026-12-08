# BF16 weight packing at `5302042dc`

A projection reads consecutive BF16 weights for each output channel. The NPU consumes up to 32 channels at the same input position. The runtime transposes a bounded group of columns on the host and reuses it across the output row groups of that call. The next call rereads the source. This preserves in-place updates and address reuse. [Runtime](../tinygrad/runtime/ops_xdna.py) · [Design and fallback layouts](../docs/developer/xdna.md#packing-bf16-projection-weights-on-the-host)

## Measured behavior

These measurements use the [pinned SmolLM2-135M baseline](xdna-measurements.md), its 17-token prompt, three-term BF16 projections, FP32 KV cache, and capacity of 1,024. The normal profiler ran panels first, then the packet transpose in a fresh process. Each run generated eight tokens and passed all 49,152 CPU logit comparisons at each step. The largest absolute difference was 0.00004673.

| Normal profile | Packet transpose | Host panels |
| --- | ---: | ---: |
| Prefill | 53.31 s | 41.45 s |
| Five successive warm replays in seconds | 6.057, 6.100, 6.198, 6.470, 6.747 | 6.098, 6.438, 6.040, 6.042, 6.186 |
| Median time in dense projections per replay | 3.41 s | 3.11 s |

A second pair ran in reverse order with packing timers. Prefill weight-source reads fell from 2,816,999,424 to 268,959,744 bytes. At decode, both paths still read 268,959,744 bytes per token and submitted 1,458 dense projection commands. Median host weight preparation fell from 1.41 to 0.86 s. The panel timer covers reading and transposing the source. Copies into outgoing packets also take time, and are counted in whole-program timing. [Diagnostic fields and full results](../docs/developer/xdna.md#packing-bf16-projection-weights-on-the-host)

## Repeat the comparison

Enter `nix develop` at the repo root. The loop uses the same compiled kernels and grouped attention in both processes. Add `--model /path/to/SmolLM2-135M-Instruct` to reuse a local checkpoint. For a separate diagnostic comparison add `--profile-packing` and use fresh output filenames.

```sh
for panels in 1 0; do
  XDNA_MATVEC=1 XDNA_BF16_PANELS="$panels" python -m examples.xdna_llm \
    --device XDNA --linear-dtype bfloat16-residual --kv-dtype float32 \
    --max-context 1024 --tokens 8 --verify \
    --prompt 'Paris is the capital of France. Berlin is the capital of Germany. Rome is the' \
    --profile "/tmp/xdna-smollm2-panels-$panels.json"
done
```

Prefill shows the largest end-to-end improvement. The warm decode ranges overlap. A next experiment is to read one dense projection's weights by DMA from its original buffer object, checking changed weights at the same address against the current implementation. That would test how much of the remaining per-token host preparation and copying can be removed.
