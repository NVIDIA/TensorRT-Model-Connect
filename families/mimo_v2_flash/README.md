# MiMo V2 Flash

This family builds `XiaomiMiMo/MiMo-V2-Flash` at revision
`8b60b288e8325b7890fcdfe32bbb1d172c591a2d` into a native TensorRT
`text_generation` Task. The original E4M3 weights, FP32 scales and dynamic
128-feature activation quantization are preserved. Residuals and unquantized
parameters use BF16; normalization reductions, routing and expert accumulation
use the reference FP32 boundaries.

Install this directory's requirements in the builder and reference environment.
The original Transformers reference also needs version 4 of
`kernels-community/finegrained-fp8` cached before running offline. The reference
uses Transformers 5.19.0's built-in MiMo implementation. Its loader explicitly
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

FP8 constants stay compact in each plan. Their original small scale tables and a
validated unit dequantization scale are separate bundle sections and execution
inputs, preventing constant folding from expanding all parameters into FP32 in
the plan. The graph applies each activation and weight block scale after its
128-feature dot product, then accumulates blocks in order. Dequantization, expert
selection, activation quantization and matrix multiplication are TensorRT graph operations.
The fixed builder workspace limit is 4 GiB. Building and executing the full model
require substantial host memory, GPU memory and local storage; plan loading for
each generated token also reads the full parameter set.

The tests compare the original FP8 checkpoint loader with production dense and
MoE decoder plans across dynamic lengths, including sinks, routing, repeat calls
and the vocabulary head. The pinned checkpoint test compares exact generated
IDs and decoded text through the public build, native Task and CLI, and checks
invalid requests followed by recovery.

```bash
pytest families/mimo_v2_flash/tests --e2e-model mimo-v2-flash
```
