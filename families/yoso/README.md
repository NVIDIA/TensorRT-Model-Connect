# YOSO

Native FP32 masked-token vocabulary logits for `uw-madison/yoso-4096` at revision
`51a64263ef39d9e633f821a13ec9fafe5711061f`.

The checkpoint uses deterministic expectation attention. The graph normalizes
queries and keys, computes `(1 - acos(q @ k.T) / pi) ** hash_code_len`, multiplies
values by those probabilities, and normalizes each context vector. It implements
the trained MLM transform and vocabulary decoder. It uses no stochastic hashes
or custom GPU kernels.

Supply pretokenized IDs to `masked_text_to_token_scores`. Every supplied ID is
valid, including the padding ID; all token types are zero. Learned positions
start at 2, matching YOSO's embedding offset. The checkpoint tokenizer metadata
establishes mask ID 50264. Output rows contain raw vocabulary logits for those
mask positions in sequence order. The tokenizer's declared `name_or_path`
identifies the score vocabulary (`roberta-base` for the pinned checkpoint).

The default dynamic profile covers 1–64 tokens. `max_sequence_length` can raise
the build profile to the 4096-position checkpoint capacity. Raw-text tokenization,
stochastic hashing, the optional convolution branch, FP16, quantization,
batching, and KV caches are not supported.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/yoso/tests --e2e-model yoso -q
```

Set `TRTMC_YOSO_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the pinned
checkpoint, native CLI, and DSO directory. The checkpoint directory must include
`tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json`.
The E2E compares every returned
vocabulary logit with Transformers at multiple lengths and checks mask mapping
and invalid requests. The selected E2E exercises lengths up to 64, not 4096.
