# Kolors ChatGLM prompt token features

This family builds the complete ChatGLM prompt encoder from
`Kwai-Kolors/Kolors-diffusers` at revision
`7e091c75199e910a26cd1b51ed52c28de5db3711`. The `text_to_token_features`
Task returns 4096-dimensional rows in FP32 for one sequence of supplied token
IDs. It includes all 28 causal multi-query attention blocks, half-head rotary
positions with adjacent pairs, RMS normalization, all SwiGLU MLPs and final
normalization. Published FP16 checkpoint tensors are promoted to FP32.

Every supplied token ID is valid, including zero. The default sequence
profile spans 1–64 tokens; requests start at position zero with no retained
KV state. Tokenization, the diffusion UNet/VAE/scheduler and image generation
are outside this prompt-feature slice.

The direct native Task test strictly loads the pinned weights into independent
Diffusers 0.43 `ChatGLMModel`, without changing its computation, and compares
every token row at lengths 1, 5, 13, 32 and 64, plus a repeated short request,
using `atol=0.001` and `rtol=0.0001`. The CLI emits a `[token, feature]` matrix
of shape `[length, 4096]`. The reference uses PyTorch's standard CPU SDPA.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/kolors/tests --e2e-model kolors -q
```

Set `TRTMC_KOLORS_MODEL_DIR`, `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT`
to the pinned pipeline root and native build.
