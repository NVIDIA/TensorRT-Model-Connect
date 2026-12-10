# Bamba hybrid decoder token features

This family builds `ibm-ai-platform/Bamba-9B-v1` at revision
`50ec8766310eae056e05e42ba70df45645912e1e` for `text_to_token_features`,
FP32, one sequence, and one GPU. It implements all 32 hybrid decoder blocks:
29 Mamba state-space mixers and attention at layers 9, 18, and 27,
with every SwiGLU feed-forward block and final RMS normalization.
The native Mamba graph includes causal depthwise convolution, learned
positive time steps, the full state recurrence, D skip connections,
gating before RMS normalization, and the output projection. Attention uses
grouped KV heads and rotary positions on the first half of each head.

Transformers 5.16.1 is required: its default rotary implementation honors
Bamba’s half-head rotary factor. The 5.2 implementation computes full-head
frequencies despite the same configuration.

The recurrence runs as a TensorRT loop. Its state starts at zero for each
request; state/KV reuse and generation are outside this feature slice.
Inputs are exact unpadded token IDs and contiguous positions from zero.
Every supplied ID is valid, including zero. The default profile spans
1 through 64 tokens and returns a 4096-dimensional row per token.

The direct test compares the FP32 engine to the pinned Transformers 5.16.1
`BambaModel` loaded in FP64. The higher-precision reference limits projection
rounding before large terms cancel in adjacent residual blocks. The comparison
uses `atol=0.001` and `rtol=0.0001` at lengths 1, 5, 13, 32, and 64, then
repeats a short request.
A separate small hybrid fixture checks the same native Task and recurrence
across several reference chunk boundaries; it is not checkpoint qualification.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/bamba/tests --e2e-model bamba -q
```

Set `TRTMC_BAMBA_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
