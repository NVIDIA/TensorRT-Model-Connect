# DepthPro

Build [Apple DepthPro-hf](https://huggingface.co/apple/DepthPro-hf) as a single-device
TensorRT bundle with `task=image_to_metric_geometry`, in fp16 (default) or fp32. DepthPro's
DINOv2 towers, patch pyramid, fusion decoder and field-of-view head execute in TensorRT.

The task accepts contiguous UInt8 or Float32 RGB images with up to 16,777,216 pixels.
Float32 RGB values are in [0,1]. The runtime resizes the normalized image to 1536 × 1536,
calibrates inverse depth using the predicted horizontal field of view, and returns depth
and 3D points in metres on the original image grid. The projection assumes square pixels,
a centered principal point and a pinhole camera. Axes are x right, y down and z forward.

The checkpoint is obtained separately under its publisher's terms. Graph topology and
test oracle follow Transformers 5.2.0 (Apache-2.0); see the
[DepthPro reference](https://github.com/huggingface/transformers/tree/v5.2.0/src/transformers/models/depth_pro).
Fixture provenance is listed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

## Precision

`--precision fp16` (the default) runs the three DINOv2 towers, the fusion decoder and the
field-of-view head in fp16. Layer-norm statistics are computed in float32, and the engine
input and outputs stay float32. `--precision fp32` builds the float32 engine (TF32 off).

TensorRT 11.5, batch 1, 1536 × 1536 network input, engine GPU time per image (median of
30 runs):

| Precision | B200 | B300 | Plan |
|---|---|---|---|
| fp32 | 414.5 ms | 364.6 ms | 3683 MiB |
| fp16 (default) | 27.4 ms (15.1x) | 26.9 ms (13.5x) | 1851 MiB |

Against Transformers FP32 on 48 ImageNet validation images, the fp16 engine has a mean
absolute relative depth error of 0.34% (B300) and 0.38% (B200), 2.4% and 3.6% on the worst
image, and a focal length error of 0.12% to 0.14% (0.64% worst). Most of this error comes
from the fusion decoder and the depth head: building them in float32 lowers the worst image
to 1.3% but makes the engine 3.6x slower. A float32 field-of-view branch lowers the focal
length error to 0.03% at 1.3x the time; a float32 residual stream in the towers changes
nothing. No fp16 build gave a non-finite value.

## FP8 quantization study (not shipped)

No FP8 or NVFP4 checkpoint of DepthPro exists, so FP8 self-quantization of the DINOv2
projections was measured with TensorRT 11.5 on B200 and B300. It is not offered:
`--quantization fp8` stays refused. FP8 is up to 1.64x faster than the fp16 default, but
the depth error grows 7x or more for every recipe, including FP8 weights with fp16
activations.

Recipe: FP8 e4m3 weights with one scale per tensor (`amax / 448`, computed while the engine
is built), static per-tensor FP8 input scales (largest input over the calibration images /
448, measured by an fp16 engine of the same graph during the build), fp16
Quantize/Dequantize before each GEMM; query, key and value share one input scale. The patch
embeddings, layer norms, attention products, the fusion decoder and both heads stay as in
the fp16 default. Calibration ran on the repository test image and its mirror image, or on
32 ImageNet validation images (ImageNet calibration below). Engine GPU time per image
(median of 30), and error against Transformers FP32 on 48 other ImageNet validation images:

| FP8 projections | B200 | B300 | Plan | Depth error mean (worst image) | Focal error mean |
|---|---|---|---|---|---|
| none (fp16 default) | 27.4 ms | 26.9 ms | 1851 MiB | 0.34% to 0.38% (3.6%) | 0.12% to 0.14% |
| q, k, v, attention output, fc1, fc2 of all three towers | 20.5 ms (1.34x) | 16.4 ms (1.64x) | 991 MiB | 8.2% to 9.5% (115%) | 3.3% to 3.5% |
| same, ImageNet calibration | 20.2 ms (1.36x) | 16.5 ms (1.63x) | 991 MiB | 4.6% to 5.3% (53%) | 1.0% to 1.2% |
| same, without the FFN of layers 0, 17, 18, 19 and 23 | 20.9 ms | - | 1109 MiB | 7.4% (22%) | 3.3% |
| q, k, v only, all towers | 25.4 ms | - | 1627 MiB | 3.9% (15%) | 1.3% |
| fc1, fc2 only, all towers | 22.8 ms | - | 1276 MiB | 4.1% (18%) | 1.6% |
| attention output only, all towers | 26.1 ms | - | 1773 MiB | 2.8% (13%) | 1.8% |
| all six, patch tower only | 20.6 ms | - | 1559 MiB | 6.0% (23%) | 0.74% |
| fc1, fc2 of the patch tower, without the outlier layers | 24.2 ms | - | 1693 MiB | 2.8% (11%) | 0.42% |
| FP8 weights only (fp16 activations), all towers | 27.9 ms | - | 1203 MiB | 3.3% (24%) | 0.60% |

Depth error is the mean absolute relative error of the metric depth over the image; focal
error is the relative focal length error. The FP8 input of the FFN second projection has
outliers in layers 17 to 19 and 23 (up to 21x the median of that projection), but leaving
those layers in fp16 does not help. Per-channel weight scales do not help either (3.7% for
q, k, v of the patch tower, 5.6% for FP8 weights only). The loss is in the weights
themselves: the Transformers FP32 model with FP8-rounded projection weights of all three
towers already has 2.3% mean depth error (8.2% worst) on 24 of these images, 2.1% from
the patch tower alone, while the fp16 engine has 0.34%. No FP8 build gave a non-finite
value. NVFP4 was not measured, because it is lossier than FP8.
