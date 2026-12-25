# Janus-Pro aligned image features

This family implements the understanding vision path of
`deepseek-community/Janus-Pro-1B` at revision
`1655280bb75959cc1cb85529a2a8b26e7016072e` as `image_to_spatial_features`
on one GPU, in fp16 by default (`--precision fp32` keeps the FP32 engine). It includes the complete 24-layer vision encoder, final
LayerNorm, and two-layer language-space aligner. No class token is inserted.

The native runtime accepts contiguous float32 RGB HWC images in `[0,1]`.
It applies Pillow bicubic resizing with the longest side at 384 pixels,
rounds resized dimensions to nearest with ties to even, enforces a minimum
side of 14, pads centrally with RGB 127, and normalizes with mean/std 0.5.
The result is one `image_features` map with shape `2048 x 24 x 24`, stride 16,
and the exact resize/padding transform from source image edges.

The E2E test compares three non-square images against the independent
Transformers 5.2 FP32 `JanusModel.get_image_features` result, after
converting its aligned patch rows to CHW: the FP32 case at `atol=0.003`,
`rtol=0.0001`, the fp16 case by the relative L2 error (at most 0.08) and the cosine (at
least 0.995) of each map (`manifests/janus-pro-1b-fp16.json`; measured 0.013
to 0.029 and 0.9996 to 0.9999 on B200 and B300).
A separate native preprocessing test covers both orientations, square input,
tie rounding, and the minimum-side rule against the Pillow processor.
Chat, language generation and VQ image generation are outside this
image-feature Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/janus/tests --e2e-model janus -q
```

Set `TRTMC_JANUS_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_janus.so`. Without a model directory, the
pinned checkpoint must be locally cached.

The resizer limits the source and each intermediate image to 32 Mi pixels.
Bundles record the decoded pixel limit and a 512 MiB decoder allocation budget
so the CLI can enforce those bounds while loading an encoded image.

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the previous
FP32 engine (TF32 off). In fp16 the weights, GEMMs, attention and activations
are fp16, the layer norms take fp32 statistics, and the engine input (pixels)
and output (`image_features`) stay fp32, so the runtime and bundle layout are
unchanged.

One 384 x 384 image, TensorRT 11.5, engine time per image including the host
synchronization (medians of 7 rounds):

| GPU | FP32 | fp16 | Speedup | Plan FP32 / fp16 |
|---|---|---|---|---|
| B200 | 10.62 ms | 1.20 ms | 8.9x | 1184 / 596 MiB |
| B300 | 9.58 ms | 1.29 ms | 7.4x | 1184 / 599 MiB |

On 48 held-out COCO validation images, against the FP32 Transformers vision
tower and aligner, the fp16 features have a mean relative L2 error of 2.9% to
3.6% (largest 9.5%; the Transformers fp16 tower itself has 1.2%, largest
2.8%). Fed to the FP32 Janus language model with eight question styles (965
teacher-forced answer positions), they give a mean KL divergence of 0.00003 to
0.00004 and 99.6% top-1 agreement with the FP32 features, and the same greedy
answer (24 tokens) for 44 to 45 of 48 images. No non-finite value occurred
there or for noise, black, white and strongly letterboxed inputs.

## FP8 quantization study (not shipped)

No FP8 or NVFP4 checkpoint of Janus-Pro exists, so FP8 was measured by
quantizing the original checkpoint while the fp16 engine is built: W8A8 with a
per-tensor weight scale `amax / 448` and static per-tensor input scales
calibrated with ModelOpt `FP8_DEFAULT_CFG` (max) on 512 COCO validation
images (every fourth one a wide strip, for heavy letterboxing), fp16
Dequantize. The recipe follows the ModelOpt small-encoder guideline: the q, k,
v, `fc1` and `fc2` projections of all 24 encoder layers and both aligner
layers; the attention output projection, the patch embedding, the positions
and the norms stay fp16. No input scale is above 20 times the median of its
kind. The plan size (596 to 328 MiB) shows that the weights stay 8-bit; no
non-finite value occurred.

Same images, prompts and harness as the precision section (TensorRT 11.5,
48 held-out images, FP32 Janus language model fed the engine features):

| GPU | Recipe | Image fp16 / FP8 | Plan | Feature error | KL | Top-1 | Same greedy answer |
|---|---|---|---|---|---|---|---|
| B200 | fp16 (default) | 1.20 ms | 596 MiB | 0.029 | 0.00003 | 99.6% | 44 / 48 |
| B200 | FP8 recipe | 1.04 ms (1.15x) | 328 MiB | 0.267 | 0.0051 | 97.9% | 33 / 48 |
| B300 | fp16 (default) | 1.29 ms | 599 MiB | 0.036 | 0.00004 | 99.6% | 45 / 48 |
| B300 | FP8 recipe | 0.96 ms (1.35x) | 328 MiB | 0.267 | 0.0053 | 97.5% | 31 / 48 |

Every projection kind alone already moves the features far more than fp16
(B200, speed against fp16):

| FP8 projections | Speed | Feature error | KL | Same greedy answer |
|---|---|---|---|---|
| q, k, v | 1.03x | 0.164 | 0.0026 | 38 / 48 |
| `fc1` | 1.04x | 0.202 | 0.0029 | 35 / 48 |
| `fc2` | 1.05x | 0.145 | 0.0014 | 38 / 48 |
| aligner | 1.01x | 0.055 | 0.0003 | 45 / 48 |
| `fc1` and `fc2` | 1.11x | 0.232 | 0.0031 | 33 / 48 |
| recipe plus attention output | 1.16x | 0.281 | 0.0071 | 31 / 48 |

FP8 is 1.15x to 1.35x faster, but the feature error grows from about 3% to
27% and the language model answers differently for a third of the images
(KL about 150 times the fp16 KL), and no projection subset keeps the loss small
while giving more than 5% speed. FP8 is therefore not added. Smaller input
scales make it worse (times 0.3 and 0.1: KL 0.17 and 1.1).
