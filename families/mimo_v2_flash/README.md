# MiMo V2 Flash

This family builds `XiaomiMiMo/MiMo-V2-Flash` at revision
`8b60b288e8325b7890fcdfe32bbb1d172c591a2d` into a native TensorRT
`text_generation` Task. The original E4M3 weights, FP32 scales and dynamic
128-feature activation quantization are preserved. Residuals and unquantized
parameters use BF16; normalization reductions, routing and expert accumulation
use the reference FP32 boundaries.

Install this directory's requirements in the builder and reference environment.
Cache the manifest-pinned version 4 snapshot of
`kernels-community/finegrained-fp8` before running offline. The test registers
the local kernel for Transformers 5.19.0's built-in MiMo reference. Its loader
keeps `lm_head` unquantized because the published checkpoint stores that head in
BF16 without an FP8 scale tensor. MTP weights are outside this greedy decoder's
scope.

```bash
trtmc build /path/to/MiMo-V2-Flash -o mimo-v2-flash.bundle --precision bf16
trtmc run mimo-v2-flash.bundle --runtime-root /path/to/runtime --prompt Hello --max-new-tokens 2 --temperature 0 --use-chat-template false
```

The supported profile is one request, 1–64 prompt tokens and 1–8 new tokens,
with a total capacity of 72. Generation is greedy. Raw prompts, a single user
message with an optional system instruction, and the template's explicit
thinking switch are supported. The tokenizer uses NFC normalization and the
published byte BPE. EOS is 151645. Sampling, adapters, MTP, distributed execution
and dynamic KV caches are rejected.

The bundle contains an embedding plan, 48 decoder plans and a vocabulary head.
The runtime recomputes the current prefix and loads one plan at a time, bounding
resident GPU parameter storage. It supports MiMo's asymmetric QK/value head
sizes, partial RoPE with separate full/sliding frequencies, sliding-layer sinks,
value scaling, the first dense MLP and the remaining routed expert layers.
The profile remains inside the checkpoint's 128-token sliding window.

FP8 constants stay compact in each plan. A build-time unit scale dequantizes
groups of four 128-feature blocks before expert selection. The original scale
tables are separate bundle sections and execution inputs. The graph applies
each activation and weight block scale after its dot product, then accumulates
the blocks in order. TensorRT performs these operations in the decoder graph.
The builder workspace limit is 4 GiB for dense, embedding and head plans and
12 GiB for MoE decoder plans. Building and executing the full model require
substantial host memory, GPU memory and local storage. Plan loading for each
generated token also reads the full parameter set.

The tests compare the original FP8 checkpoint loader with production dense and
MoE decoder plans across dynamic lengths, including sinks, routing, repeat calls
and the vocabulary head. The pinned checkpoint test compares exact generated
IDs and decoded text through the public build, native Task and CLI, and checks
invalid requests followed by recovery.

Before running E2E, cache the manifest-pinned Hub snapshot or set
`TRTMC_MIMO_V2_FLASH_MODEL_DIR` to a prepared local checkpoint. The test
runs offline. Use the [model validation guide](../../website/docs/extend/model-validation.md)
to prepare the CLI, runtime and native build. Keep the contents of an opened
bundle immutable for the task lifetime. To publish an update, atomically
replace the path and load the new bundle in a new task.

```bash
pytest families/mimo_v2_flash/tests --e2e-model mimo-v2-flash
```
