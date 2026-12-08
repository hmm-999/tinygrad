# Matched model measurements on Ryzen AI 5 340

Runs on December 7, 2026 used the AIE2P NPU, tinygrad backend revision `8e05d9d36` and the Nix flake's FastFlowLM 1.0.14. The quantized Qwen comparison uses the same stored weights, tokenizer, input IDs, greedy sampling and 1,024-token context limit. The two inference engines choose their own arithmetic and cache implementations. The installed FLM AIE2P catalog has no BF16 text-generation entry for either checkpoint and no SmolLM2 entry in either precision. [Settings, samples and SHA-256 digests](xdna-matched-models.json) · [Nix package](../flake.nix)

| Checkpoint and stored weights | Tinygrad on raw XDNA | FastFlowLM on the same NPU |
| --- | --- | --- |
| SmolLM2-135M-Instruct, BF16 projections with three-term residual activations | Previous verified run, 42.38 s prefill and 4.66 s/token median warm decode. All eight output steps passed the CPU logit and greedy checks. | Unavailable in installed catalog |
| SmolLM2-135M-Instruct, published Q4_K_M | First token agreed with CPU. Prefill violated the logit tolerance. | Unavailable in installed catalog |
| Qwen3-0.6B, BF16 GGUF | Renderer rejected the embedding lookup during prefill. | Unavailable in installed catalog |
| Qwen3-0.6B, FLM Q4NX repacked losslessly as GGUF Q4_1 | Renderer rejected the embedding lookup during prefill. Tinygrad CPU independently produced all eight FLM token IDs. | Median request took 0.510 s for eight output tokens, including 0.413 s prefill for 30 input tokens. |

## Quantized Qwen3

The FLM file supplies every weight, including the quantized output head. The pinned BF16 GGUF header supplies tensor shapes, model parameters and tokenizer metadata. The repacker validates 595,984,384 four-bit codes, all 37,249,024 scale and offset values, and the 114 BF16 tensors. Two independent invocations produced the same output SHA-256. This is a host-side file conversion specific to this checkpoint. Tinygrad's GGUF loader and raw driver remain its execution path. [Repacker](../extra/xdna/qwen3_q4nx_to_gguf.py) · [Vendor weights](https://huggingface.co/FastFlowLM/Qwen3-0.6B-NPU2) · [Pinned BF16 GGUF](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/tree/60b85c0e3d8fe0f6474f406922a26d12aca4550d)

FLM served one warm-up followed by five measured requests with zero prefix-cache hits. Median prefill throughput was 72.60 input tokens/s. The first output token came from prefill. FLM reported 116.96 tokens/s by dividing eight outputs by the interval for seven subsequent model forwards. Normalizing to those seven forwards gives 102.34 decode forwards/s for this short run. Client wall time includes the entire request. FLM returned the same text six times. That text encodes to the same eight IDs emitted by tinygrad CPU using the repacked weights. The endpoint did not provide full FLM logits. The BF16 CPU reference agreed for the first six tokens and then diverged. Each precision has its own CPU reference. [Qwen3 template](https://github.com/ROCm/FastFlowLM/blob/7ad6ebdabff0464e4bb6ff3b6c5bf964bf0f65a4/src/common/AutoModel/modeling_qwen3.cpp)

Both Qwen formats hit `XDNA window needs nonnegative bounded shifts` in prefill. The normal graph reads BF16 embedding rows indexed by the prompt. A diagnostic that widened just the embeddings to FP32 produced bit-identical CPU logits across eight steps. XDNA rejected that graph as well. Its masked lookup indexes a 1,024-wide row with `token_id << 10`. The next compiler target is a bounded, masked embedding gather for this shape, including BF16 storage. The performance comparison needs a successful, CPU-verified run through subsequent layers.

## Quantized SmolLM2

The published Q4_K_M file mixes 166 Q5_0, 16 Q4_K, 14 Q6_K, 15 Q8_0 and 61 FP32 tensors. Tinygrad XDNA took 200.385 s to produce the prefill logits and chose CPU's first token, `3575` (` capital`). The maximum absolute error across 49,152 logits was 0.697662. Verification stopped at that step. The profile showed 211 FP32 GEMMs following weight unpacking. This failed run supplies no valid decode timing. [Pinned GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) · [Previous BF16 run](xdna-direct-gemm.md#measured-model)

Fourteen FP16 block scales across nine Q6_K tensors are subnormal. A host control changed just those scales to signed zero, reproducing a maximum logit difference of 0.697650 against the original checkpoint. Running the XDNA renderer’s generated conversion code on the host changed 250 weights in a block with scale bits `0x8398`. These observations implicate subnormal handling during FP16 scale widening. The two reported maxima summarize separate comparisons against the original CPU run. A regression should compare the dequantized block and then repeat the full-model logit check.

## Linked-list answer check

Using the same model and precision definitions, we asked each model to reverse `2 -> 5 -> 9 -> null` and output only the list. The context limit was 1,024, sampling was greedy, thinking was off, and the reply limit was 24 tokens. Six requests per FLM model included one warm-up and five measured requests, all with zero cached prompt tokens. The saved data includes the literal prompts and each measured request time. [Results](xdna-matched-models.json)

| Checkpoint | Result | Median warm FLM request |
| --- | --- | ---: |
| Qwen3-0.6B | BF16 and four-bit tinygrad CPU produced the same 17 IDs including end of turn. Four-bit FLM returned the same visible text, `The reversed list is: 9 -> 5 -> 2 -> null.` The order is correct and the extra words fail the format requirement. Both raw tinygrad NPU runs stopped in prefill with the bounded-shift renderer error. | 0.700 s |
| Qwen3.5-2B | FLM Q4_K produced exactly `9 -> 5 -> 2 -> null` in all six requests. This model has a different tokenizer and generated 10 tokens. | 0.832 s |

For Qwen3-0.6B, FLM prefills 41 tokens and feeds the four fixed non-thinking suffix IDs during decode. Tinygrad prefills all 45 input IDs. Compare entire requests when using this template. On CPU, the first token `The` had probability 0.470 with BF16 weights and 0.578 with four-bit weights. Both runs chose the same tokens on this prompt. This single example measures ordering and format adherence. A longer, fixed token count is needed for sustained throughput.

To repeat, use the CPU and XDNA commands below with the Qwen3-0.6B files, the string at `.linked_list_model_check["qwen3_0.6b"].tinygrad_rendered_prompt`, fresh reference and output paths, and `--tokens 24`. For FLM use the saved `flm_q4.request` or `flm_q4_k.request` under the respective model with the corresponding serve tag. The installed catalog contained 62 AIE2P entries. Only EmbeddingGemma-300M carries the unquantized label, and it returns embeddings. [Pinned FLM catalog](https://raw.githubusercontent.com/ROCm/FastFlowLM/v1.0.14/src/model_list.json)

## Coverage of the Qwen3.5-2B shapes

Subsequent work executed these real Qwen3.5-2B projection shapes on raw XDNA in BF16 and in FLM’s packed Q4_K layout. The loader check below describes the earlier whole-model attempt. [New projection measurements](xdna-qwen35-projections.md)

The earlier loader check below preceded the verified native Q4_K decoder and Q8 vocabulary head. Both tinygrad and FLM now generate with the installed checkpoint. [Full Qwen3.5-2B results](xdna-qwen35-generation.md)

This earlier check used the generic GGUF entry point. On tinygrad CPU, `safe_load` reads its 356 stored tensors. The first feed-forward up projection occupies a byte tensor shaped `[192, 8, 4736]` in FLM's packed layout. Passing that same file to `Transformer.from_gguf` raises `ValueError: Invalid GGUF format!` before model execution. The lossless 0.6B converter covers Q4_1 and requires that specific checkpoint.

On backend revision `4948a9b47`, a host-side check called `direct_gemm_eligible` for one decode row with contiguous BF16 operands. The selector accepted both feed-forward directions for SmolLM2 (576 ↔ 1,536) and rejected both for Qwen3-0.6B (1,024 ↔ 3,072) and Qwen3.5-2B (2,048 ↔ 6,144). This checks the direct BF16 schedule’s coverage. A native four-bit projection also needs the appropriate weight layout and arithmetic. The SmolLM2 DMA comparison measured elapsed time and submission counts. Establishing a DRAM bandwidth ceiling would require a bandwidth measurement. [Selection rules](../tinygrad/renderer/xdna_gemm.py) · [Model measurements](xdna-direct-gemm.md#measured-model) · [Qwen3.5-2B configuration](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json)

## Reproduce

Run in `nix develop` from the fork root. Set `bf16` to the pinned Qwen BF16 GGUF above. Use a fresh output directory.

```sh
work=$(mktemp -d)
python -m extra.xdna.qwen3_q4nx_to_gguf \
  "$HOME/.config/flm/models/Qwen3-0.6B-NPU2/model.q4nx" "$bf16" "$work/qwen-q4.gguf"
python -c 'import json,sys,pathlib; p=json.load(open(".agents/xdna-matched-models.json")); pathlib.Path(sys.argv[1]).write_bytes(p["qwen"]["rendered_prompt"].encode())' "$work/qwen.prompt"
for device in CPU XDNA; do
  DEV="$device" HALF=0 python -m extra.xdna.gguf_decode_bench \
    --model "$work/qwen-q4.gguf" --prompt-file "$work/qwen.prompt" --tokens 8 --context 1024 \
    --reference "$work/qwen-q4-reference.npz" --output "$work/qwen-q4-$device.json"
done
```

For BF16 Qwen, substitute the BF16 GGUF and use fresh reference and result paths. For the widened-embedding diagnostic, add `--fp32-embedding` to both CPU and XDNA commands and use another reference. For quantized SmolLM2, use the pinned Q4_K_M GGUF and write the plain prompt from the recorded request to the prompt file without a trailing newline. Its tokenizer produces 17 input IDs. The harness compares the entire logit vector and the greedy ID at each step with FP32 KV on tinygrad and `rtol=atol=2e-4`. [Decode benchmark](../extra/xdna/gguf_decode_bench.py)

For FLM, start the server in one terminal and issue six successive requests from another. The recorded request uses `think=true` so FLM applies the same template as the tinygrad prompt. Use the last five samples for the medians and the server log for phase timings.

```sh
flm serve qwen3:0.6b --host 127.0.0.1 --port 18272 --ctx-len 1024 \
  --prefix-cache-mb 0 --prefix-slots 0 --pmode performance
```

```sh
for i in 1 2 3 4 5 6; do
  jq -c '.qwen.flm.request' .agents/xdna-matched-models.json | \
    curl --fail --silent --show-error -H 'Content-Type: application/json' --data-binary @- \
       -w '\n%{time_total} s\n' http://127.0.0.1:18272/v1/completions
done
```
