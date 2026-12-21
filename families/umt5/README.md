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

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds FP32 only.

- The pinned checkpoint has 16.6M weights; 16.4M of them are the shared token
  embedding (256,384 x 64), which is a row lookup, not a GEMM. The encoder
  has two layers of width 64 (four heads of 16) with a gated feed-forward
  width of 128: about 5 million multiply-adds for 64 tokens and under 0.1
  GMAC at the 512-token profile limit.
- These GEMMs (K and N of 64 or 128) are too small for an FP8 GEMM to be
  faster than FP32; the engine time is kernel launches, RMS normalization and
  the per-layer relative-position bias.
- NVFP4: 4-bit encoder weights would save under 1 MB of weight reads.
- The larger public UMT5 checkpoints (`google/umt5-small` to
  `google/umt5-xxl`) ship only `pytorch_model.bin`, and this family reads
  `model.safetensors`; encoder-only UMT5 exports use `UMT5EncoderModel`
  metadata, which this family rejects. Revisit FP8 if the family adds such a
  checkpoint.
