# Blenderbot

Install this family's build dependencies with
`python -m pip install -r families/blenderbot/requirements.txt`.

Native FP32 encoder token features for `facebook/blenderbot-400M-distill`.
The manifest pins the exact Hugging Face revision used by the E2E.

The task is `text_to_token_features`. The family owns scaled token embeddings,
learned positions starting at zero, two pre-normalized bidirectional encoder
blocks, exact erf GELU, and final encoder layer normalization. It returns each
supplied token's 1280-dimensional encoder feature. This slice does not run the
autoregressive decoder or generate conversational responses.

Supply pretokenized IDs. Every supplied ID is valid, including ID 0; no padding
is inferred. Output rows retain the original token IDs and sequence positions,
without byte offsets. Raw-text tokenization is not supported. The default
dynamic profile covers 1–64 tokens and can be increased through
`max_sequence_length` to the 128-position checkpoint limit. FP16, quantization,
batching, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/blenderbot/tests --e2e-model blenderbot -q
```

Set `TRTMC_BLENDERBOT_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The E2E compares every feature
with the independently loaded Transformers encoder for lengths 1, 5, 13, 32,
64, and 5, and checks token mapping and invalid requests.
