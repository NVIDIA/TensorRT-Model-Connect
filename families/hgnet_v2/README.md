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

## FP8 study (not shipped)

FP8 was measured against the fp16 plan with TensorRT 11.5 and is not offered.
Recipe tried (no official FP8 config exists for HGNet-V2): dense (one-group)
convolutions as e4m3 with a per-output-channel weight scale and a static
per-tensor input scale (largest input over 256 ImageNet images / 448), fp16
Dequantize; the stem, the depthwise downsample and light-block convolutions stay
fp16. Same request and images as in Precision:

| GPU | Variant | Engine ms | Request ms | vs fp16 request | Plan MiB | Mean relative L2 stage2 / 3 / 4 | Lowest cosine stage4 |
|---|---|---|---|---|---|---|---|
| B200 | fp16 | 0.79 | 3.40 | 1.00x | 65.2 | 0.97% / 0.84% / 0.89% | 0.9998 |
| B200 | FP8, all 80 dense convolutions | 0.97 | 3.09 (other job: fp16 2.88) | 0.93x | 35.6 | 27% / 23% / 28% | 0.785 |
| B200 | FP8, stages 3 and 4 (56) | 0.94 | 3.72 | 0.91x | 38.1 | 1.3% / 8.4% / 11% | 0.984 |
| B300 | fp16 | 0.77 | 3.82 | 1.00x | 65.3 | 1.0% / 0.85% / 0.90% | 0.9998 |
| B300 | FP8, all 80 dense convolutions | 1.07 | 4.14 | 0.92x | 35.6 | 27% / 23% / 28% | 0.787 |
| B300 | FP8, stages 3 and 4 (56) | 0.98 | 4.01 | 0.95x | 38.2 | 1.0% / 8.4% / 11% | 0.984 |


Why it is not shipped: every FP8 variant is slower than the fp16 engine on both
GPUs (the 1x1 aggregation convolutions read a concatenation of six or seven maps
and the e4m3 kernels with 64 to 512 channels at batch 1 do not beat the fp16
ones; FP8 of only the stage 1 and 2 convolutions or of only the aggregation
convolutions was also slower on B200), and the feature error grows 10x to 30x
over fp16. The network already amplifies rounding: fp16 alone gives about 1%
relative L2. NVFP4 was not tried: TensorRT has no FP4 convolution.
