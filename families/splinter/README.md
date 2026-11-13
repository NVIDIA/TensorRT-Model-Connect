# Splinter

Native FP32 token features for `tau/splinter-base` at revision
`d6bc929405a27b7502bbab767f615c89b0e52373`.

Although its metadata declares `SplinterForQuestionAnswering`, the pinned
checkpoint contains only the `splinter` encoder weights. It has no question-aware
span-selection head. This family implements the pretrained encoder and does not
initialize or claim a question-answering head.

The single-sequence task is `text_to_token_features`. Supply pretokenized IDs;
raw-text tokenization and paired segment IDs are not supported. Every supplied
ID is valid, including the padding ID. All token types are zero, positions start
at zero on each request, and the native output retains every token row and ID.
The graph preserves word-plus-type-plus-position embedding order, bidirectional
attention, exact erf GELU, and the checkpoint's layer norm epsilon.

The default dynamic sequence profile covers 1–64 tokens. Set
`max_sequence_length` at build time up to the checkpoint's 512-position limit.
FP16, quantization, batching, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/splinter/tests --e2e-model splinter -q
```

Set `TRTMC_SPLINTER_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The native E2E compares all
features at multiple sequence lengths with the independent Transformers
`SplinterModel` reference and exercises invalid IDs, lengths, and raw text.
