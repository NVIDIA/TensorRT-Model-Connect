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
The engine builds in fp16 by default; `--precision fp32` builds the FP32 engine and
`--quantization fp8` the FP8 engine below. BF16, other quantizations, batching, and KV
caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/splinter/tests --e2e-model splinter -q
```

Set `TRTMC_SPLINTER_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The native E2E compares all
features at multiple sequence lengths with the independent Transformers
`SplinterModel` reference on synthetic IDs and one English question and passage,
and exercises invalid IDs, lengths, and raw text. The fp32 case matches every
feature (absolute 0.001); the fp16 and FP8 cases bound, per request, the largest
feature error, the smallest and mean per-token cosine and the relative error
(fp16: 1.0, 0.99, 0.999, 0.05; FP8: 8.0, 0.6, 0.8, 0.7).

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

## FP8 quantization

`--quantization fp8` (with the default `--precision fp16`) quantizes the original
checkpoint while the engine is built; no FP8 weights are stored. No FP8 checkpoint of
Splinter exists, so the recipe follows the public FP8 recipes of small text encoders:
every encoder linear W8A8.

| Part | Precision |
|---|---|
| query, key, value, attention output dense, intermediate dense and output dense of all 12 layers | FP8 e4m3: per-tensor weight scale (`amax / 448`), static per-tensor input scale, fp16 Dequantize |
| embeddings, layer norms (fp32 statistics), attention products and softmax, GELU | fp16 / fp32 as in the fp16 build |

The input scales are `max(abs(input)) / 448` over 512 SQuAD v1.1 training question and
passage pairs (`calibrate_fp8_scales.py`; half cut to 64 tokens, half to 512), stored in
`fp8_activation_scales.json`. No scale is above 20 times the median of its kind.
Attention is built from explicit matmuls here, so the attention output dense quantizes
too.

TensorRT 11.5, batch 1, engine time against the fp16 default, B200 / B300:

| Profile | Tokens | fp16 (ms) | FP8 (ms) | Speedup |
|---|---|---|---|---|
| 1–64 (default) | 16 | 0.334 / 0.329 | 0.285 / 0.277 | 1.17x / 1.19x |
| 1–64 (default) | 64 | 0.335 / 0.338 | 0.290 / 0.280 | 1.16x / 1.21x |
| 1–512 | 128 | 0.376 / 0.398 | 0.332 / 0.439 | 1.13x / 0.91x |
| 1–512 | 512 | 0.582 / 0.610 | 0.505 / 0.473 | 1.15x / 1.29x |

The plan is 171 MiB instead of 250 MiB; 84 of its 134 layers are FP8 kernels. On the
400 SQuAD validation pairs above the mean token cosine against Transformers fp32 is
0.9977 (1st percentile 0.992) and the relative feature error 6.5%, on both GPUs, with
no non-finite value. With the linear probe above, the FP8 features give exact match
32.7% and F1 42.3% (Transformers and fp16: 33.6% and 43.0%), and 85.9% of the predicted
spans equal the Transformers ones. Leaving the attention output, the intermediate or the
output dense, or the first or last layers in fp16 lowers the relative error only to 4.5%
to 5.9%, at 1.02x to 1.15x instead of 1.17x (B200, 16 tokens), so every projection stays
FP8. The FP8 E2E case (`splinter-base-fp8`) fails with activation scales multiplied by 0.3
or 0.1 (mean token cosine 0.70 or less against the bound 0.8).
