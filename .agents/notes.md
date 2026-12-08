# XDNA project notes

This fork runs tinygrad's LLM through the Linux `amdxdna` driver. The goal is faster, CPU-verified generation on the Ryzen AI 5 340. FastFlowLM provides a performance target. GPU comparisons are occasional milestones.

| Where to look | What it answers |
| --- | --- |
| [Backend design](xdna-design.md) | How a tensor operation reaches the NPU, what the runtime owns, and which limits matter when changing it. |
| [Measurements and checkpoints](xdna-measurements.md) | Which model, precision, prompt and timing produced each result, how to repeat it, and where time remains. |
| [Developer guide](../docs/developer/xdna.md) | Detailed experiments, known accuracy failures, driver ABI details and source references. |
| [Repository instructions](../AGENTS.md) | Test, lint, typecheck and commit conventions. |

Keep timing records with their source revision, workload, correctness result and comparison mode. Temporary profiles can be regenerated from the commands in the measurements note.
