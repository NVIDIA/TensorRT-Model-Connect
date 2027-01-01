# Ovis2 aligned visual-token features

This family builds the complete image path of `thisisiron/Ovis2-1B-hf` at
revision `9d91fce00dd32ac9bc5b53bc93c5d4ef804e0c8b` for
`image_to_spatial_features` in fp16 (default) or FP32, batch one, on one GPU.
It includes all 24 RMS-normalized vision blocks, 2x2 patch merging,
the 65,531-class visual tokenizer, LayerNorm and softmax, and multiplication
by the learned language-space visual embedding table. The output is an
`image_features` map of shape `896 x 16 x 16`, stride 28.

The native Task accepts only 448x448 float32 RGB HWC source images in `[0,1]`.
Pixels are quantized to uint8 and normalized with the checkpoint's CLIP means
and deviations. At this size the complete published image processor selects
one canvas, keeps the image dimensions, and introduces no crop or padding.
The source-to-processed transform is identity. Other source sizes are rejected;
resizing, multi-tile inputs, visual indicators, and language generation are
outside this initial Task slice.

The direct test compares two image inputs against the independent
Transformers 5.16.1 `Ovis2Model.get_image_features` output in FP32 with the official
Torchvision processor defaults: the FP32 build at `atol=0.001`, `rtol=0.0001`;
the fp16 build (manifest `ovis2-1b-fp16.json`) with a largest difference of 0.01,
a relative L2 of 0.015 and a cosine of at least 0.999 for every 28x28 cell (measured
at most 0.0023, 0.0064 and at least 0.99973 on B200 and B300).
A CPU test separately compares the complete native preprocessing output.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/ovis2/tests --e2e-model ovis2 -q
```

Set `TRTMC_OVIS2_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.

## Precision

The default build is fp16: weights, residual stream, attention, projections and the
visual-embedding product are fp16. Every RMS norm, the classifier LayerNorm and the
softmax over the 65,531 visual tokens run in float32 (fp16 RMS statistics overflow and
give wrong features), and the image input and the feature output stay float32, so the
runtime is the same for both precisions. `--precision fp32` builds the previous FP32
engine (TF32 off).

TensorRT 11.5.0.63, engine GPU time per image (median of 100 calls):

| GPU | FP32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 21.83 ms | 1.83 ms | 11.9x |
| B300 | 20.26 ms | 1.76 ms | 11.5x |

The plan shrinks from 2.38 to 1.19 GiB. On 48 held-out Imagenette validation images
(resized to 448x448) against the FP32 Transformers model, the fp16 features have a
mean cell cosine of 0.99995 (1st percentile 0.9995, lowest 0.953), a mean relative L2
of 0.0095 (largest 0.033) and no non-finite value. A bf16 build was measured worse
(relative L2 0.032, lowest cell cosine 0.82) and is not offered.

## FP8 quantization study (not shipped)

`--quantization fp8` is not offered. No FP8 or NVFP4 checkpoint of this model exists, so
FP8 was measured by quantizing the original weights while the engine is built
(per-tensor e4m3 weights, `amax / 448`) on top of the fp16 build, with the recipe of
the other vision encoders: query, key, value, attention output, gate, up and down
projections of all 24 blocks. The patch embedding, norms, the visual-token classifier,
its softmax and the visual-embedding product stay fp16 or float32. TensorRT 11.5.0.63,
same images and metrics as the precision table above (48 held-out Imagenette images,
FP32 Transformers model as reference; relative L2 and 1st percentile from B300, B200
within 0.002; lowest cell cosine over both GPUs):

| Build | B200 time | B300 time | Plan | Mean relative L2 | 1st percentile cell cosine | Lowest cell cosine |
|---|---|---|---|---|---|---|
| fp16 (default) | 1.83 ms | 1.76 ms | 1.19 GiB | 0.0095 | 0.9995 | 0.953 |
| FP8, all projections, calibrated static activation scales | 1.89 ms (0.97x) | 1.67 ms (1.06x) | 0.91 GiB | 0.124 | 0.933 | 0.66 to 0.70 |
| FP8 without the attention output projection, static scales | 1.77 ms (1.03x) | 1.61 ms (1.09x) | 0.93 GiB | 0.120 | 0.932 | 0.66 to 0.67 |
| FP8, all projections, activation scales computed in the engine on every call | 3.87 ms (0.47x) | 5.98 ms (0.30x) | 0.91 to 1.04 GiB | 0.126 | 0.922 | 0.57 to 0.64 |

Static activation scales were calibrated on 128 other Imagenette images (largest
absolute input / 448, the statistic of ModelOpt max calibration). Smaller recipes on
B300 with static scales do not reach a small loss either: query, key and value only
0.095 mean relative L2 (1.71 ms), gate and up only 0.064 (1.67 ms), down only 0.052
(1.73 ms), the first and last two or four blocks kept fp16 0.107 and 0.096. Quantizing
the visual-token classifier as well cuts the plan to 0.66 GiB at the same speed and
loss. No output was non-finite.

Why it is not shipped: every FP8 recipe loses 5x to 13x more than fp16 against the
FP32 model (likely because the softmax over the 65,531 visual tokens amplifies small
changes of the classifier input), and the speed gain is at most 1.09x with static
scales; with scales computed in the engine the build is 2x to 3x slower than fp16.
NVFP4 was not measured, since it is lossier than FP8.
