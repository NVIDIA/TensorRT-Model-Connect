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

Use `trtmc::ImageMaskExemplarToSemanticSegmentation` from `trtmc/perception.hpp`
to run the bundle. The family test includes a standalone SDK consumer.
