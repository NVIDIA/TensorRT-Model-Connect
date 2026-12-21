# Granite SWA token features

This family implements `ibm-granite/granite-swash-2b` at revision
`af1e3227100b61088eead48389ab5409b5d0e39c` as `text_to_token_features`
in FP32 on one GPU. Supply pretokenized IDs; the output contains all final
2560-dimensional backbone rows. All supplied tokens participate in attention,
including padding ID 100256.

The graph includes all 24 layers and their declared full/sliding causal
attention order, grouped KV, default rotary positions, learned attention sinks,
RMSNorm, and SwiGLU.
It preserves the checkpoint's embedding multiplier 12, residual multiplier
0.28, and attention multiplier `1/128`. Sliding layers retain 128 causal keys.
The default sequence profile is 1–192 tokens, configurable up to 8192.

The manifest qualifies lengths 1, 5, 128, 129, and 192, padding IDs as real
tokens, repeated requests, and invalid inputs against the independent
Transformers 5.16.1 FP32 eager backbone at `atol=0.001`, `rtol=0.0001`.
Raw text, the vocabulary head, KV caching, generation, MoE checkpoints,
and per-layer NoPE/rotary variants are outside this Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/granite_swa/tests --e2e-model granite_swa -q
```

Install `families/granite_swa/requirements.txt` in an isolated family environment.
Set `TRTMC_GRANITE_SWA_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_granite_swa.so`. Without a model directory,
the pinned checkpoint must be locally cached.

Set `TRTMC_NATIVE_BUILD_DIR` to the CMake build with tests enabled. The E2E
runner compares several requests on one loaded Task instance.
