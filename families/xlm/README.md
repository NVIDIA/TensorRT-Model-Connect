# XLM

Native FP32 masked-token vocabulary logits for `FacebookAI/xlm-mlm-en-2048`
at revision `6eb6401a142611ae90f3d6bc606b97384f1c9961`.

The family implements the noncausal English encoder, learned absolute positions,
post-residual layer normalization, exact erf GELU, and the checkpoint's dense
vocabulary head. The task is `masked_text_to_token_scores`. Its output contains
one raw-logit row per mask token, ordered by sequence position, with columns in
checkpoint vocabulary-ID order. It applies no softmax.

Supply pretokenized IDs. The checkpoint's dictionary mask is `mask_index=5`;
its generation-helper `mask_token_id=0` does not select score rows. Every supplied
token participates in attention, including ID 2. Token types and multilingual
language embeddings are not used. Raw-text tokenization is not supported.
`vocab.json` is validated against the English checkpoint vocabulary size and
reserved IDs. The declared vocabulary identity is `FacebookAI/xlm-mlm-en-2048`.
Other XLM checkpoint geometries are rejected.

The default dynamic profile covers 1–64 tokens and can be increased at build
time through `max_sequence_length` up to the 512-position checkpoint capacity.
Inputs without a mask, invalid IDs, out-of-profile lengths, causal generation,
adaptive softmax, multilingual checkpoints, FP16, and quantization are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/xlm/tests --e2e-model xlm -q
```

Set `TRTMC_XLM_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the pinned
checkpoint, native CLI, and DSO directory. The E2E compares all vocabulary logits
at selected mask positions against Transformers across multiple sequence lengths
and verifies position mapping and invalid requests.
