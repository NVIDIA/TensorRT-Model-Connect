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
