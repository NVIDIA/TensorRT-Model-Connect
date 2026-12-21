# HGNet-V2 B4

The [ustc-community/hgnet-v2](https://huggingface.co/ustc-community/hgnet-v2) backbone runs through the `image_to_spatial_features` Task with one image, one GPU, and an fp16 TensorRT plan by default (`--precision fp32` for FP32). The classifier architecture is not part of this profile.

The Task accepts RGB8 or normalized float RGB rounded to RGB8, resizes to 640×640 using the checkpoint's original Pillow bilinear processor, and returns contiguous FP32 CHW maps.

| Map | Shape | Stride in processed pixels |
|---|---|---|
| `stage2` | 512 × 80 × 80 | 8 |
| `stage3` | 1024 × 40 × 40 | 16 |
| `stage4` | 2048 × 20 × 20 | 32 |

The source-to-processed transform describes the full-image resize with zero offsets.

## Precision

The plan builds in fp16 by default; `--precision fp32` builds the previous FP32 plan
(TF32 off). The batch norms are folded in FP64 as before, then the folded weights and
all activations are fp16; the input and the three maps stay FP32 at the engine
boundary. A folded weight beyond the fp16 range fails the build.

TensorRT 11.5, one 640 × 640 image, request = input copy, engine and copy of the three
FP32 maps (23 MiB) to the host, median of 7 rounds of 50:

| GPU | fp32 request ms | fp16 request ms | fp16 vs fp32 | engine fp32 / fp16 ms | plan MiB fp32 / fp16 |
|---|---|---|---|---|---|
| B200 | 7.41 | 3.40 | 2.18x | 4.71 / 0.79 (5.96x) | 128.3 / 65.2 |
| B300 | 7.35 | 3.82 | 1.92x | 4.45 / 0.77 (5.76x) | 128.3 / 65.3 |

Against Transformers FP32 on 300 ImageNet validation images, the fp16 maps have a mean
relative L2 error of 0.97% / 0.84% / 0.89% (stage2 / stage3 / stage4; largest 3.1%) and
a cosine of at least 0.9995; no non-finite value. Most of the fp16 request is the copy
of the FP32 maps to the host.
