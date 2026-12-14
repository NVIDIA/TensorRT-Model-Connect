# BEiT document classification

This family runs [DiT Base fine-tuned on RVL-CDIP](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip)
with the `image_to_class_scores` Task and the TensorRT backend. It takes one
RGB document image and returns the 16 named RVL-CDIP class logits in checkpoint
order. The unquantized FP32 encoder uses the trained 224×224 patch grid,
LayerScale, and mean pooling over the patch tokens.

Install the family requirements in your build environment. Build and classify
a document with the shared CLI:

```sh
trtmc build microsoft/dit-base-finetuned-rvlcdip --precision fp32 -o dit-base-rvlcdip.bundle
trtmc classify dit-base-rvlcdip.bundle --image document.png
```

The fixture licenses are listed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
