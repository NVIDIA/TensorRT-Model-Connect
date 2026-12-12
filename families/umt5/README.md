# UMT5

Native FP32 encoder token features for `huggingface-mic/umt5-small-mic` at revision
`f9c27bb237c5dd19b004e20d8ecbc9b140f991e8`.

The task is `text_to_token_features`. The family owns the encoder's shared token
embedding, RMS pre-normalization, unscaled bidirectional attention with a separate
learned relative-position bias in every layer, gated GELU-new feed-forward blocks,
and final RMS normalization. It returns every supplied token's 64-dimensional
encoder feature. This slice does not run the autoregressive decoder or generate
text from the conditional-generation checkpoint.

Supply pretokenized IDs. Every supplied ID is valid, including ID 0. No padding
is inferred, positions restart at zero, and output rows retain the input IDs and
sequence indices. Raw-text tokenization is not supported. The default dynamic
profile covers 1–64 tokens; `max_sequence_length` can set a build profile between
1 and 512. The selected E2E qualifies lengths through 64. FP16, quantization,
batching, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/umt5/tests --e2e-model umt5 -q
```

Set `TRTMC_UMT5_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the pinned
checkpoint, native CLI, and DSO directory. The E2E compares all encoder features
against Transformers at lengths 1, 5, 13, 32, 64, and 5, and checks token mapping
and invalid requests. Unit tests cover signed relative buckets, exact/logarithmic
boundaries, and saturated distances against the independent reference.
