# Original Doge token features

This family implements `SmallDoge/Doge-320M` at revision
`2249aa221c3a526eeb261b7ded3f46b6211c3efa` as `text_to_token_features`
in FP32 on one GPU. It consumes pretokenized IDs and returns all final
512-dimensional token rows. Every supplied position is valid, including ID 2.

The graph follows the checkpoint's original custom model: 16 layers,
grouped KV heads, rotary positions, learned value-dependent attention bias
`exp(A * softplus(dt_proj(V)))`, learned residual scales, RMSNorm, and SwiGLU.
The supported profile stays within both the original rotary context and
`keep_window_size`, so top-k mask pruning and frequency extension never apply.
The default profile is 1–64 tokens, configurable up to 2048.

The reference uses the pinned checkpoint's `modeling_doge.py` and
`configuration_doge.py` with `transformers==4.55.4` in an isolated family
environment. The newer built-in Doge architecture adds Q/K norms and changes
dynamic-mask dimensions, so it cannot load these weights faithfully.
The E2E test asserts that no reference weights are missing or mismatched.
The production builder reads weights directly and does not execute custom
checkpoint code.

The manifest qualifies lengths 1, 5, 13, 32, and 64, ID 2, repeated requests,
and invalid inputs against the independent custom FP32 reference at
`atol=0.001`, `rtol=0.0001`. Raw text, the LM head, KV caching, generation,
MoE variants, pruned attention, and extended rotary contexts are outside this
Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/doge/tests --e2e-model doge -q
```

Install `families/doge/requirements.txt` in the family environment. Set
`TRTMC_DOGE_MODEL_DIR` to the pinned checkpoint including its two custom Python
files, `TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory
containing the backend and `libtrtmc_model_doge.so`. Without a model directory,
the pinned snapshot must be locally cached.
