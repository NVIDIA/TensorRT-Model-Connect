# HGNet-V2 B4

The [ustc-community/hgnet-v2](https://huggingface.co/ustc-community/hgnet-v2) backbone runs through the `image_to_spatial_features` Task with one image, one GPU, and FP32 TensorRT. The classifier architecture is not part of this profile.

The Task accepts RGB8 or normalized float RGB rounded to RGB8, resizes to 640×640 using the checkpoint's original Pillow bilinear processor, and returns contiguous FP32 CHW maps.

| Map | Shape | Stride in processed pixels |
|---|---|---|
| `stage2` | 512 × 80 × 80 | 8 |
| `stage3` | 1024 × 40 × 40 | 16 |
| `stage4` | 2048 × 20 × 20 | 32 |

The source-to-processed transform describes the full-image resize with zero offsets.
