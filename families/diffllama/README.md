# DiffLlama token features

This family implements `kajuma/DiffLlama-0.3B-handcut` at revision
`c2ad1209f1c1ebd4d4ab2eaf5c8002b541b87140` as `text_to_token_features`
in FP32 on one GPU. It accepts pretokenized IDs and returns all final
2048-dimensional hidden states. Every supplied position participates in
causal attention; no padding mask is inferred from IDs.

The graph includes all 16 checkpoint layers, grouped KV projection,
Llama-3 frequency scaling, paired value heads, learned differential
coefficients, per-pair RMS normalization without affine parameters,
pre-attention and pre-MLP RMSNorm, SwiGLU, and final RMSNorm.
The default sequence profile is 1–64 tokens, bounded by the checkpoint's
configured position limit when changed explicitly.

The pinned manifest qualifies lengths 1, 5, 13, 32, and 64 and repeated
requests against the independent Transformers FP32 eager reference at
`atol=0.001`, `rtol=0.0001`. Invalid IDs, empty or oversized sequences,
and raw text are rejected. The vocabulary projection, KV caching, and
autoregressive generation are outside this Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/diffllama/tests --e2e-model diffllama -q
```

Set `TRTMC_DIFFLLAMA_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_diffllama.so`. Without a model directory,
the test requires the pinned snapshot in the local Hugging Face cache.
