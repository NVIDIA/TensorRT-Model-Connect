# MVP

Native encoder token features for `RUCAIBox/mvp` at revision
`c1d9aeb879f3079101f716f1f6e7109fdd18b4e9`. The engine builds in fp16 by default;
`--precision fp32` builds the float32 engine.

The task is `text_to_token_features`. The family owns token and learned position
embeddings, embedding layer normalization, and 12 bidirectional encoder blocks
with post-residual layer normalization and exact erf GELU. Model positions start
at offset 2. It returns each supplied token's 1024-dimensional encoder feature.
This slice does not run the decoder, generate text, or use prompt tuning.

Supply pretokenized IDs. Every supplied ID participates in attention, including
the padding ID 1; no padding is inferred. Output rows retain the input IDs and
zero-based sequence indices without byte offsets. Raw-text tokenization is not
supported. The default dynamic profile covers 1–64 tokens and can be increased
through `max_sequence_length` to the 1024-position checkpoint limit. Quantization,
batching, prompt tuning, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/mvp/tests --e2e-model mvp -q
```

Set `TRTMC_MVP_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the pinned
checkpoint, native CLI, and DSO directory. The E2E compares every encoder feature
with Transformers at lengths 1, 5, 13, 32, 64, and 5, and checks token mapping
and invalid requests. The fp32 case (`mvp`) keeps the element tolerance; the fp16
case (`mvp-fp16`) bounds the relative L2 error of every token row at 0.05.

## Precision

The fp16 engine stores every weight in fp16 and runs the embeddings, the
projections, the attention and GELU in fp16; the layer norm statistics are
computed in float32 and the output stays float32, so the runtime is unchanged.
Engine time on TensorRT 11.5 (16 / 64 tokens, default profile):

| GPU | fp32 | fp16 (default) |
|---|---|---|
| B200 | 1.74 / 1.81 ms | 0.37 / 0.38 ms |
| B300 | 1.45 / 1.58 ms | 0.37 / 0.37 ms |

The plan is 391 MiB instead of 778 MiB. On 128 held-out WikiText-2 test
paragraphs (96 of 64 tokens and 32 shorter ones, 7,367 token rows) the fp16
features differ from the float32 Transformers encoder by 0.2% to 0.3% relative
L2 for a typical row; the worst row is 9.6% (B300) and 17.5% (B200), and at most
one row is above 10%. Mean token cosine is 0.99999, lowest 0.985. The largest
activation (the `fc2` output, about 3,300) stays far below the fp16 range, and
no output is non-finite on random, repeated and single-token inputs. The fp16
E2E case measured at most 0.018 (bound 0.05).

## FP8 study (not shipped)

`--quantization fp8` is not offered. No FP8 or NVFP4 checkpoint of MVP exists,
so an FP8 (W8A8) build self-quantized from the checkpoint was measured on
TensorRT 11.5: q/k/v (one shared input scale), the attention output projection,
`fc1` and `fc2` of all 12 encoder layers; FP8 e4m3 weights with one scale per
output channel; static per-tensor input scales (`max(abs(input)) / 448` over 160
cnn_dailymail articles cut to 64 tokens and 32 cut to 512 tokens, no scale above
20 times the median of its kind); fp16 Dequantize. All 48 GEMMs of the plan take
FP8 inputs and FP8 weights.

Engine time against the fp16 default (16 / 64 tokens, default profile):

| GPU | fp16 (default) | FP8 | speed |
|---|---|---|---|
| B200 | 0.37 / 0.38 ms | 0.32 / 0.33 ms | 1.14x / 1.16x |
| B300 | 0.37 / 0.37 ms | 0.39 / 0.39 ms | 0.93x / 0.95x |

With a 512-token profile FP8 is 1.21x / 1.30x faster at 128 / 512 tokens on
B200 and 1.14x / 1.27x on B300. The plan is 247 MiB instead of 391 MiB.

Quality against the float32 Transformers encoder on the same 128 paragraphs
(7,367 token rows; same on both GPUs):

| Build | typical row (median relative L2) | rows above 0.1 | rows above 1.0 | mean cosine | lowest cosine |
|---|---|---|---|---|---|
| fp16 (default) | 0.002 to 0.003 | 0 to 1 | 0 | 0.99999 | 0.985 |
| FP8 | 0.062 | 344 | 7 | 0.9964 | 0.27 |

The worst rows are punctuation tokens. Leaving q/k/v, the attention output,
`fc1` or `fc2` (or both `fc2` and the attention output) in fp16, or the first or
last layers, keeps the worst row between 1.19 and 1.29. FP8 is not shipped: it
turns a few token features into different vectors and is not faster on B300 at
the default profile; the smaller plan does not make up for that. NVFP4 was not
measured.
