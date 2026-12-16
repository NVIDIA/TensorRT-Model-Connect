# SegGPT ViT Large

This family builds [BAAI/seggpt-vit-large](https://huggingface.co/BAAI/seggpt-vit-large)
with native FP32 TensorRT. It implements `image_mask_exemplar_to_semantic_segmentation`
through the public SDK. One request supplies a target RGB image, a separate
exemplar RGB image, and an aligned row-major integer map of exemplar class IDs.
Class ID 0 is background. The result uses the target image's dimensions.

The engine processes one target and one exemplar on one GPU. Images use
contiguous HWC uint8 or normalized FP32 RGB with axes of at most 8192 pixels.
SegGPT assigns palette entries to the range from zero to the largest exemplar
class ID, which must be at most 255. The output's class IDs are local to the
request.

```sh
python -m tensorrt_model_connect build BAAI/seggpt-vit-large --precision fp32 --output seggpt.bundle
```

Use `trtmc::ImageMaskExemplarToSemanticSegmentation` from `trtmc/perception.hpp`
to run the bundle. The family test includes a standalone SDK consumer.
