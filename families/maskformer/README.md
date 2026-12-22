# MaskFormer semantic segmentation

Builds [facebook/maskformer-swin-tiny-coco](https://huggingface.co/facebook/maskformer-swin-tiny-coco) for TensorRT with FP16 (the default) or FP32, a batch of one, and one GPU. The semantic task returns COCO class IDs at the original image resolution through the CLI and C/C++ SDK.

The graph implements the Swin-T backbone, the feature pyramid, and the DETR decoder. It combines the predicted masks and class probabilities at stride four. The native runtime resizes the scores before selecting the winning class per pixel.

The engine has a fixed input profile. The default is 800×1344. To use another resolution, set both image dimensions to multiples of 32 up to 1344 at build time. The runtime performs a bilinear resize to the profile. Select the profile that matches the checkpoint processor's aspect-ratio and size-divisor calculation for your input.

## Precision

`--precision fp16` is the default. The backbone, feature pyramid, decoder and semantic head run in float16; the
group-norm statistics run in float32 and the engine input and scores stay float32. `--precision fp32` builds the
checkpoint's own precision with TF32 off.

Measured with TensorRT 11.5, batch 1, the 800×1344 profile (median engine time, no pre- or post-processing).
Quality: 50 COCO val2017 images resized to the profile, argmax class maps at stride four against Transformers float32.

| Item | FP32 | FP16 (default) |
|---|---|---|
| Latency, B200 / B300 | 10.75 / 10.40 ms | 2.32 / 2.29 ms (4.6x / 4.5x) |
| Plan size | 193 MiB | 96 MiB |
| Pixels equal to Transformers FP32 (worst image) | 100% | 99.88% (98.3%) |
| Mean IoU against Transformers FP32 | 1.000 | 0.990 |
| Non-finite outputs | 0 | 0 |

The FP16 build takes about 4 minutes instead of under 1.

The real-checkpoint test compares the CLI and both SDK consumers with the Transformers FP32 post-processed mask at the original image size: FP32 needs 99.9% pixel accuracy and 0.98 mean
IoU, FP16 needs 99.5% and 0.97 (measured 99.94% and 0.997). See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test image and the [original Model Zoo](https://github.com/facebookresearch/MaskFormer/blob/main/MODEL_ZOO.md) for the checkpoint terms.

## FP8 quantization study (not shipped)

`--quantization fp8` is not offered. An FP8 build was measured against the FP16 default with real TensorRT engines
(the study code is not in the family) and does not pay for its quality loss. No FP8 or NVFP4 MaskFormer checkpoint
exists on the Hub, so the study self-quantized the original checkpoint: per-tensor weight scales for linears and
per-output-channel weight scales for convolutions (`max(abs) / 448`), static activation scales from the max input over
128 COCO val2017 images, `input -> Quantize -> Dequantize(fp16) -> MatMul or Convolution`. NVFP4 was not tried: it
cannot run the convolutions, and FP8 already gives little.

TensorRT 11.5, batch 1, 800×1344. Quality (B200; B300 within 0.3 points): 50 other COCO val2017 images, argmax class maps at stride four against
Transformers FP32 (no COCO panoptic labels were used).

| Variant (FP8 layers) | B200 latency | B300 latency | Plan | Pixels equal | Mean IoU |
|---|---|---|---|---|---|
| FP16 (default) | 2.32 ms | 2.29 ms | 96 MiB | 99.88% | 0.990 |
| Feature-pyramid and projection convolutions (9) | 2.25 ms (1.03x) | 2.24 ms (1.03x) | 91 MiB | 99.29% | 0.968 |
| Swin q/k/v, MLP and patch merging (63) | 2.29 ms (1.01x) | 2.17 ms (1.06x) | 72 MiB | 98.52% | 0.907 |
| Both (72) | 2.24 ms (1.03x) | 2.11 ms (1.09x) | 68 MiB | 98.47% | 0.915 |
| Both and the Swin attention output projection (84) | 2.23 ms (1.04x) | 2.11 ms (1.09x) | 66 MiB | 98.43% | 0.906 |

Reasons:

- Speed: at most 1.03x on B200 and 1.09x on B300. The dense 3×3 feature-pyramid convolutions are fast in FP16 already,
  and the Swin-T linears are small GEMMs per 7×7 window.
- Quality: every FP8 variant changes 6 to 13 times more pixels than FP16 (0.7% to 1.6% against 0.12%), and the Swin
  linears drop the mean IoU against Transformers from 0.99 to about 0.91 (worst image 86% equal pixels). No activation
  scale is an outlier (largest ratio to the median of its kind: 7.9, the third patch merging), so no exclusion list
  fixes this.
- No output was non-finite. The plans hold real FP8 kernels (17 to 113 layers with FP8 inputs). The attention output
  projection, which TensorRT 11.4 could not compile after the fused attention, builds and runs on TensorRT 11.5.
