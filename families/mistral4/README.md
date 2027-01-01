# Mistral 4

This family owns `mistral4` conditional text generation, including multi-head
latent attention, interleaved YaRN rotary positions, the router, all selected
experts, shared experts and autoregressive decoding. Its initial profile is
`Walltim3/Mistral-Small-4-REAP-89e` at revision
`bc897c4fd30103fb06b5e51cc2dfea0da5c30f3e`.

The native Task accepts one ASCII instruction or its instruction-content token
IDs. It applies the published single-user chat template with
`reasoning_effort="none"`. The formatted instruction is limited to 48 tokens;
`max_new_tokens` is 1 through 16, default 16, within a 64-token complete-prefix
profile. Greedy generation returns generated token IDs and decoded text.

Build with `task=conditional_text_generation`, `backend=trt`, `precision=fp32`,
batch size one and one GPU. Every learned language parameter participates.
Published BF16 weights are retained losslessly in the bundle, passed to the
engines as BF16 inputs and widened to FP32 inside the engines for computation.
Three TensorRT engines handle embedding, a parameterized decoder layer reused
for all 36 layers, and the final norm/head. This avoids serializing multiple
copies of the expert topology or retaining the entire expanded model on the
GPU. Native execution retains the original BF16 weights in host memory, checks
them once when they are first loaded, and streams each BF16 layer to the GPU
without host-side expansion. Host memory must accommodate approximately 168 GB
of weights plus working buffers. It recomputes the prefix and has no KV cache.
Multimodal inputs, reasoning mode, parallelism and additional quantization are
unsupported in this profile.

The E2E tests compare the public C++ Task API against the complete unmodified
source model with official CPU offload and FP32 layerwise casting. A separate
complete-model test verifies that this lossless storage arrangement matches
ordinary FP32 execution. Both E2E cases require exact generated IDs and text.
Set `TRTMC_MISTRAL4_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and optionally
`TRTMC_MISTRAL4_REFERENCE_PYTHON`, then run:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/mistral4/tests --e2e-model mistral4 -q
```
