# YOSO

Native fp16 (default) or FP32 masked-token vocabulary logits for `uw-madison/yoso-4096` at revision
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
stochastic hashing, the optional convolution branch, quantization,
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

## Precision

`--precision fp16` is the default; `--precision fp32` builds the previous FP32
engine (TF32 off). The fp16 engine keeps the weights, embeddings, residual
stream, projections, attention and head in fp16; layer-norm statistics and the
unit-length normalization of queries, keys and attention outputs run in float32,
the cosine is clamped to [-1, 1] before `acos`, and the logits leave the engine
as float32, so the runtime is unchanged.

Engine GPU time per call (median, one sequence, TensorRT 11.5.0.63):

| GPU | Profile | FP32 | fp16 | Speedup |
|---|---|---|---|---|
| B200 | 64 tokens (default) | 1.65 ms | 0.54 ms | 3.1x |
| B200 | 512 tokens | 5.21 ms | 1.13 ms | 4.6x |
| B200 | 4096 tokens | 62.5 ms | 21.3 ms | 2.9x |
| B300 | 64 tokens (default) | 1.58 ms | 0.57 ms | 2.8x |
| B300 | 512 tokens | 5.08 ms | 1.10 ms | 4.6x |
| B300 | 4096 tokens | 60.6 ms | 20.8 ms | 2.9x |

The plan shrinks from 635 to 320 MiB. Against the FP32 Transformers model on
held-out WikiText-2 test passages with 15% of the tokens masked (1107, 1339
and 1508 masks at 64, 512 and 4096 tokens), the fp16 engine ranks the same
token first at 98.9% to 99.6% of the masks on B200 and B300, the mean KL is at
most 9e-5, the largest logit difference is 0.26, and the masked-token accuracy
stays within 0.2 point of FP32; no output was non-finite.

The fp16 premerge E2E case `yoso-4096-fp16` compares every returned logit with
Transformers on the E2E token IDs: largest absolute difference at most 0.5 and
cosine per masked row at least 0.9995 (measured at most 0.11 and at least
0.99998 on B200 and B300).
