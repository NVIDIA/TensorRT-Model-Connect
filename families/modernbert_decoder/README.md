# Ettin ModernBERT decoder token features

This family implements `jhu-clsp/ettin-decoder-150m` at revision
`b099375cba8b9045a87a9e6ede0b7ab32fd2f571` as `text_to_token_features`
in FP32 on one GPU. It consumes pretokenized IDs and returns the final
768-dimensional hidden state at every supplied position. All IDs participate
in causal attention, including the checkpoint's padding ID 50283.

The graph includes embedding LayerNorm, all 22 decoder layers, alternating
global and sliding causal attention, rotary positions, exact-GELU gated
MLPs, and final LayerNorm. The first layer has no additional attention
LayerNorm. The local window is `local_attention // 2`, or 64 positions.
This path follows the repository's Transformers 5.2 reference implementation,
which applies rotary positions even though the legacy checkpoint config
also contains `position_embedding_type="sans_pos"`.

The default sequence profile is 1–192 tokens, configurable up to 7999.
The E2E manifest qualifies lengths 1, 5, 64, 65, 127, and 192, repeated
requests, padding IDs as real tokens, and rejection of invalid inputs.
Native output is compared to the independent FP32 decoder at
`atol=0.001`, `rtol=0.0001`. Raw text tokenization, the vocabulary head,
KV caching, and autoregressive generation are outside this Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/modernbert_decoder/tests --e2e-model modernbert_decoder -q
```

Set `TRTMC_MODERNBERT_DECODER_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the native backend and `libtrtmc_model_modernbert_decoder.so`. Without an
explicit model directory, the pinned checkpoint must be locally cached.
