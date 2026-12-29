# X-MOD

This owner builds `facebook/xmod-base` (post-normalized X-MOD encoder with its
English language adapter `en_XX`) for the `encoding` task. The engine returns the
final hidden states; the native task returns the English-adapter features of the
first token. Batch one, one GPU, a fixed sequence capacity (default 256 tokens).

```bash
PYTHONPATH=core/builder:. python -m tensorrt_model_connect build /path/to/xmod-base -o model.bundle \
  --family xmod --task encoding --max-sequence-length 128
```

## Precision

The default build is fp16: embeddings, projections, attention, GELU, the language
adapter and the residual stream run in fp16; every layer norm takes its statistics
in float32 and the hidden states leave the engine as float32, so the runtime and
the bundle format do not change. `--precision fp32` builds the previous engine.

TensorRT 11.5.0.63, engine GPU time per call (median), batch 1:

| Profile | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 128 tokens | 1.96 ms | 0.45 ms (4.4x) | 1.89 ms | 0.49 ms (3.8x) |
| 512 tokens | 3.52 ms | 0.64 ms (5.5x) | 3.38 ms | 0.69 ms (4.9x) |

The plan shrinks from 1087 to 545 MiB (548 MiB on B300) (most of it is the 250k-token embedding
table). Quality against the FP32 Transformers `XmodModel` (English adapter) on
held-out WikiText-2 test passages: 160 passages of 4 to 126 tokens (11,309 token
rows) in the 128-token profile and 16 passages of 200 to 510 tokens (5,682 rows)
in the 512-token profile. For the masked-token check, 15% of the tokens are
masked and the checkpoint's own masked-language-model head is applied to the
engine features.

| Metric (B200 / B300) | fp16, 128 tokens | fp16, 512 tokens |
|---|---|---|
| Median relative error of a token row | 0.0030 / 0.0047 | 0.0029 / 0.0041 |
| Token rows with relative error above 0.1 | 0 / 0 | 1 / 2 |
| First-token feature cosine, lowest | 0.9999 / 0.9984 | 1.0 / 0.99997 |
| Same top masked token as FP32 | 99.8% / 99.6% | 99.4% / 99.4% |
| Masked-token accuracy (FP32: 60.6%, 65.0%) | 60.5% / 60.5% | 65.0% / 65.0% |

The residual stream peaks at about 17 (post-normalized layers), far below the
fp16 limit. No output was non-finite.

Validation compares the native task with the FP32 Transformers model for the
FP32 manifest (`xmod-base.json`) and the fp16 manifest (`xmod-base-fp16.json`).
The FP8 manifest (`xmod-base-fp8.json`) builds `--quantization fp8`.
The reference tokenizer needs Transformers 5.3.0 or newer (see
`requirements.txt`); older releases split some words differently from the
native Unigram tokenizer.

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) runs these projections of
all 12 layers as FP8 e4m3 GEMMs: query, key and value (one shared Quantize), the
feed-forward `intermediate.dense` and `output.dense`, and the English adapter
`dense1` and `dense2`. The attention output projection, the embeddings, the layer
norms and attention itself stay fp16. Weights use one scale per tensor
(`amax / 448`) computed at build time; activations use the static per-tensor
scales in `fp8_activation_scales.json`, keyed by the model config and weight
sums, so an unknown checkpoint is refused instead of built with wrong scales.
`calibrate_fp8_scales.py` recreates the file: ModelOpt `FP8_DEFAULT_CFG` (max
calibration) on the FP32 Transformers model over 512 WikiText-2 training passages
of 8 to 126 tokens and 32 of 510 tokens (the evaluation uses the test split).
A projection whose scale is more than 20 times the median of its kind would be
left in fp16; none is for `facebook/xmod-base`.

Same passages, metrics and timing as in [Precision](#precision); speed-up against
the fp16 default:

| Metric (B200 / B300) | FP8, 128 tokens | FP8, 512 tokens |
|---|---|---|
| Engine time | 0.415 ms (1.08x) / 0.384 ms (1.29x) | 0.601 ms (1.06x) / 0.557 ms (1.24x) |
| Plan | 465 MiB / 465 MiB | 466 MiB / 466 MiB |
| Median relative error of a token row | 0.093 / 0.093 | 0.091 / 0.091 |
| First-token feature cosine, mean / lowest | 0.994 / 0.945, 0.994 / 0.968 | 0.998 / 0.985, 0.998 / 0.985 |
| Same top masked token as FP32 | 94.5% / 95.0% | 93.9% / 93.9% |
| Masked-token accuracy (FP32: 60.6%, 65.0%) | 60.9% / 60.6% | 64.3% / 64.3% |

No output was non-finite. The engine has 60 FP8 GEMMs (5 per layer; TensorRT
fuses query, key and value).

Recipes measured on B200, 128 tokens (the fp16 default: 0.447 ms):

| FP8 projections | Time | Row error | Same top masked token |
|---|---|---|---|
| attention output only | 0.450 ms | 0.022 | 98.9% |
| q, k, v only | 0.442 ms | 0.045 | 96.6% |
| fc1 only | 0.478 ms | 0.059 | 97.1% |
| fc2 only | 0.467 ms | 0.053 | 98.5% |
| adapter dense1 + dense2 only | 0.478 ms | 0.020 | 98.0% |
| q, k, v, fc1, fc2 | 0.414 ms | 0.091 | 95.0% |
| q, k, v, fc1, fc2, adapter (shipped) | 0.414 ms | 0.093 | 94.6% |
| shipped + attention output | 0.448 ms | 0.096 | 94.7% |
| shipped, per-channel weight scales | 0.420 ms | 0.090 | 94.5% |

A single projection kind alone is not faster than fp16; the gain needs most of
them. Adding the attention output projection makes the engine slower (0.471 ms
on B300 against 0.383 ms) and lowers the lowest first-token cosine to 0.89, so
it stays fp16. Per-channel weight scales do not help. NVFP4 is not offered.

TensorRT note: with the Dequantize in float32 instead of fp16 (TensorRT 11.5),
the 128-token engine of this checkpoint gives wrong features (median row error
1.07, 2.5% same top masked token) while the 512-token engine is correct; the
Dequantize therefore outputs fp16.
