# SegGPT ViT Large

This family builds [BAAI/seggpt-vit-large](https://huggingface.co/BAAI/seggpt-vit-large)
with native TensorRT, fp16 by default (see Precision). It implements
`image_mask_exemplar_to_semantic_segmentation` through the public SDK. One
request supplies a target RGB image, a separate exemplar RGB image, and an
aligned row-major integer map of exemplar class IDs.
Class ID 0 is background. The result uses the target image's dimensions.

The engine processes one target and one exemplar on one GPU. Images use
contiguous HWC uint8 or normalized FP32 RGB with axes of at most 8192 pixels.
SegGPT assigns palette entries to the range from zero to the largest exemplar
class ID, which must be at most 255. The output's class IDs are local to the
request.

```sh
python -m tensorrt_model_connect build BAAI/seggpt-vit-large --output seggpt.bundle
```

## Precision

The default precision is fp16: the 24 encoder layers, the feature merge and the
decoder run in fp16, while the patch embedding, the position and token tables,
the layer-norm statistics and the engine I/O stay float32. `--precision fp32`
builds the checkpoint's own float32 engine (TF32 off).

| GPU, TensorRT 11.5 | fp32 | fp16 | speedup |
|---|---|---|---|
| B200 | 41.0 ms | 10.5 to 10.8 ms | 3.8x to 3.9x |
| B300 | 38.2 ms | 10.6 ms | 3.6x |

One target and exemplar pair, engine time only; the plan is 731 MiB against
1447 MiB. On 48 exemplar/target pairs from the FoodSeg103 validation split the
fp16 output differs from the Transformers float32 reference by 0.3 to 0.4 %
relative L2 error, the foreground IoU against the reference segmentation is
0.993 to 0.997 (pairs where the reference foreground covers at least 1 % of the
image), and the IoU against the dataset masks is unchanged (0.284).

## FP8 quantization study (not shipped)

FP8 was measured on top of the fp16 default and is not offered. Recipe:
self-quantized W8A8 of the fused query/key/value, the attention output and
both MLP projections of all 24 encoder layers (per-tensor weight scale
amax/448 computed at build time, static per-tensor activation scales from
ModelOpt `FP8_DEFAULT_CFG` max calibration on 128 FoodSeg103 training pairs,
no scale above 3.7x the median of its kind); the patch embedding, the tables,
the norms, the attention matmuls and the decoder stay fp16. TensorRT 11.5, 48
FoodSeg103 validation pairs; foreground IoU against the reference counts the
23 pairs whose reference foreground covers at least 1 % of the image:

| Build | B200 | B300 | Plan | Output rel. error | Foreground IoU vs reference | IoU vs dataset masks |
|---|---|---|---|---|---|---|
| fp16 (default) | 10.5 to 10.8 ms | 10.6 ms | 731 MiB | 0.3 to 0.4 % | 0.993 to 0.997 | 0.284 |
| FP8, 96 projections | 9.7 to 10.4 ms (1.04x to 1.08x) | 9.9 ms (1.07x) | 449 MiB | 5.2 to 5.8 % | 0.89 to 0.91 | 0.287 to 0.291 |
| FP8 without the MLP output projections | 10.0 ms | not run | 543 MiB | 5.4 % | 0.919 | 0.292 |
| FP8 without layers 0 and 1 | 10.3 ms | not run | 473 MiB | 5.8 % | 0.904 | 0.286 |
| FP8, first MLP projection only | 10.6 ms | not run | 637 MiB | 4.5 % | 0.940 | 0.287 |

Why it is not shipped: the segmentation moves away from the reference (the
foreground IoU falls from 0.99 to 0.89 to 0.94) for at most 1.08x. The IoU
against the dataset masks does not drop, but SegGPT reaches only 0.28 on these
pairs, so it cannot show a loss of this size. The speedup is small because
about half of the fp16 time is the unfused attention (relative-position add
and softmax over 1568 x 1568 scores per head), which FP8 projections do not
touch. The loss comes from per-tensor FP8 itself, not from TensorRT: ModelOpt
fake quantization of the same 96 projections in PyTorch gives the same error
(5.6 %, foreground IoU 0.887). No output was non-finite; the FP8 GEMM kernels
were in the plans.

Use `trtmc::ImageMaskExemplarToSemanticSegmentation` from `trtmc/perception.hpp`
to run the bundle. The family test includes a standalone SDK consumer.
