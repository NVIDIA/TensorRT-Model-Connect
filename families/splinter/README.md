# Splinter

Native token features for `tau/splinter-base` at revision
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
The engine builds in fp16 by default; `--precision fp32` builds the FP32 engine.
BF16, quantization, batching, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/splinter/tests --e2e-model splinter -q
```

Set `TRTMC_SPLINTER_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The native E2E compares all
features at multiple sequence lengths with the independent Transformers
`SplinterModel` reference and exercises invalid IDs, lengths, and raw text. The
fp32 case matches every feature (absolute 0.001); the fp16 case
(`splinter-base-fp16`) bounds, per request, the largest feature error at 1.0, the
smallest per-token cosine at 0.99, the mean cosine at 0.999 and the relative error at
0.05 (fp16 tactics change from build to build; the worst request seen reaches 0.36,
0.9972, 0.99967 and 0.025).

## Precision

fp16 is the default. The projections, attention products, softmax and GELU run in
fp16; the embedding sum and every layer norm take their statistics and affine term in
fp32. The engine still reads int32 IDs and writes fp32 features, so the runtime and the
bundle format do not change. `--precision fp32` builds the previous FP32 engine (TF32
off).

TensorRT 11.5, batch 1, engine time (median of 7 interleaved rounds of 200 runs), B200 /
B300:

| Profile | Tokens | fp32 (ms) | fp16 (ms) | Speedup |
|---|---|---|---|---|
| 1–64 (default) | 16 | 1.31 / 1.23 | 0.334 / 0.329 | 3.9x / 3.7x |
| 1–64 (default) | 64 | 1.40 / 1.34 | 0.335 / 0.338 | 4.2x / 4.0x |
| 1–512 | 128 | 1.76 / 1.71 | 0.376 / 0.398 | 4.7x / 4.3x |
| 1–512 | 512 | 4.26 / 4.04 | 0.582 / 0.610 | 7.3x / 6.6x |

The plan shrinks from 412 to 250 MiB (the word embedding table stays fp32).

Quality against the Transformers fp32 model on 400 SQuAD v1.1 validation question and
passage pairs (`[CLS] question [SEP] passage [SEP]`, cut to 64 tokens for the default
profile and to 128 or 512 tokens for the 512 profile; 25,492 and 60,667 tokens), B200 /
B300:

| Profile | Engine | mean token cosine | 1st percentile cosine | largest feature error | non-finite |
|---|---|---|---|---|---|
| 1–64 | fp32 | 1.000000 | 1.000000 | 0.0002 | 0 |
| 1–64 | fp16 | 0.999998 / 0.999998 | 0.999996 / 0.999995 | 0.29 / 0.57 | 0 |
| 1–512 | fp32 | 1.000000 | 1.000000 | 0.0006 | 0 |
| 1–512 | fp16 | 0.999998 / 0.999997 | 0.999996 / 0.999995 | 0.52 / 0.82 | 0 |

A start/end linear probe trained on Transformers features of 6,000 SQuAD training pairs
(384 tokens) gives the same answers from the fp16 engine's features on 1,000 validation
pairs: exact match 33.6% and F1 43.0% for both, 99.7% of the predicted spans identical
(B200).
