# RemBERT encoder

This family builds `google/rembert` at revision
`65da5133da36e29dfca67d4f0dd9f7f9db21b563` for `text_to_token_features`.
The strongly typed FP32 TensorRT graph owns the input embedding normalization,
segment-zero embedding, learned projection from the input embedding space into
the transformer width, bidirectional attention, exact GELU, and post-residual
layer normalizations.

The native task currently accepts pretokenized single-sequence IDs. Every
supplied ID is valid, including the padding ID; callers provide an unpadded
sequence. Token types are zero. Results retain the supplied IDs and sequence
indices without inventing source-text offsets. Raw-text tokenization and pair
segment inputs are outside this initial path.

The default dynamic profile covers 1–64 tokens. `max_sequence_length` can
select another upper bound within the learned position capacity. Builds use
one sequence on one GPU without quantization or a KV cache. The checkpoint
archive is read with PyTorch's `weights_only=True`; install this family's
optional `requirements.txt` dependency for builds.

After setting `TRTMC_BINARY`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_REMBERT_MODEL_DIR`, run:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/rembert/tests --e2e-model rembert -q
```

The oracle compares native token features with the upstream Transformers
reference across multiple dynamic sequence lengths, and checks token mapping
and invalid requests.
