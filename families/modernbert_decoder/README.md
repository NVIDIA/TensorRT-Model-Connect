# Ettin ModernBERT decoder token features

This family implements `jhu-clsp/ettin-decoder-150m` at revision
`b099375cba8b9045a87a9e6ede0b7ab32fd2f571` as `text_to_token_features`
on one GPU, built in fp16 by default (`--precision fp32` builds the FP32
engine). It consumes pretokenized IDs and returns the final 768-dimensional
hidden state at every supplied position. All IDs participate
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
The FP32 bundle is compared to the independent FP32 decoder at
`atol=0.001`, `rtol=0.0001`; the fp16 bundle must stay within 0.5 of every
feature and keep a cosine of at least 0.999 on every token row. Raw text
tokenization, the vocabulary head, KV caching, and autoregressive generation are
outside this Task slice.

## Precision

In fp16 the embedding, projections, rotary positions, attention and gated MLP
run in fp16. The residual stream stays float32, every LayerNorm takes its
statistics in float32, and the features leave the engine as float32, so the
runtime and the bundle format are the same for both precisions. The residual
stream reaches about 1.0e3 on WikiText-2 text, far below the fp16 limit.

TensorRT 11.5.0.63, engine GPU time per call (median), batch 1, default
192-token profile:

| Tokens | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 16 | 2.40 ms | 0.78 ms | 2.13 ms | 0.79 ms |
| 64 | 2.44 ms | 0.77 ms | 2.15 ms | 0.80 ms |
| 192 | 2.86 ms | 0.83 ms | 2.60 ms | 0.80 ms |

The plan shrinks from 572 to 290 MiB. Against the FP32 Transformers decoder on
128 held-out WikiText-2 test passages (96 of 192 tokens, 32 shorter; 21230
token rows), relative L2 per token row:

| Build | median row | rows above 0.1 | worst row | lowest cosine |
|---|---|---|---|---|
| FP32 engine | below 0.0001 | 0 | 0.0002 | 1.0 |
| fp16 engine, B200 | 0.013 | 25 | 0.48 | 0.89 |
| fp16 engine, B300 | 0.013 | 9 | 0.19 | 0.98 |
| PyTorch fp16 (reference point) | 0.0051 | 1 | 0.11 | 0.994 |
| PyTorch bf16 (reference point) | 0.039 | 511 | 0.41 | 0.918 |

No output was non-finite.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/modernbert_decoder/tests --e2e-model modernbert_decoder -q
```

Set `TRTMC_MODERNBERT_DECODER_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the native backend and `libtrtmc_model_modernbert_decoder.so`. Without an
explicit model directory, the pinned checkpoint must be locally cached.
