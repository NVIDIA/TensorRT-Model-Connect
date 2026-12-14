# MVP

Native FP32 encoder token features for `RUCAIBox/mvp` at revision
`c1d9aeb879f3079101f716f1f6e7109fdd18b4e9`.

The task is `text_to_token_features`. The family owns token and learned position
embeddings, embedding layer normalization, and 12 bidirectional encoder blocks
with post-residual layer normalization and exact erf GELU. Model positions start
at offset 2. It returns each supplied token's 1024-dimensional encoder feature.
This slice does not run the decoder, generate text, or use prompt tuning.

Supply pretokenized IDs. Every supplied ID participates in attention, including
the padding ID 1; no padding is inferred. Output rows retain the input IDs and
zero-based sequence indices without byte offsets. Raw-text tokenization is not
supported. The default dynamic profile covers 1–64 tokens and can be increased
through `max_sequence_length` to the 1024-position checkpoint limit. FP16,
quantization, batching, prompt tuning, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/mvp/tests --e2e-model mvp -q
```

Set `TRTMC_MVP_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the pinned
checkpoint, native CLI, and DSO directory. The E2E compares every encoder feature
with Transformers at lengths 1, 5, 13, 32, 64, and 5, and checks token mapping
and invalid requests.
