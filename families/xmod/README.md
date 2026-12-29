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
The reference tokenizer needs Transformers 5.3.0 or newer (see
`requirements.txt`); older releases split some words differently from the
native Unigram tokenizer.
