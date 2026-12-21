# SwiftFormer XS

The family serves `image_to_class_scores` for
[MBZUAI/swiftformer-xs](https://huggingface.co/MBZUAI/swiftformer-xs) at
`103d0c70fb0eecade81e47590d194efcd9e62bdf`. It uses a strongly typed FP32
TensorRT plan at batch size one and returns the 1,000 ImageNet logits in
checkpoint label order. Native preprocessing follows the checkpoint's
ViTImageProcessor settings.

```sh
trtmc build MBZUAI/swiftformer-xs --revision 103d0c70fb0eecade81e47590d194efcd9e62bdf -o swiftformer-xs.bundle
trtmc classify swiftformer-xs.bundle --image families/swiftformer/tests/data/beagle.png
```

The E2E test compares the native task to the Hugging Face Transformers
`SwiftFormerForImageClassification` reference. See [NOTICE](NOTICE) for the
reference and resampler provenance and [ASSET_LICENSES.md](../../ASSET_LICENSES.md)
for the fixture.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only.

- SwiftFormer-XS has about 3.5M weights (14 MB in fp32) and about 0.6 G
  multiply-adds per 224 x 224 image (the value given for SwiftFormer-XS by its
  authors). At batch 1 the engine is not bound by weight reads.
- The four stages are 48, 56, 112 and 220 channels wide. Each block is a
  depthwise 3 x 3 convolution and a 1 x 1 convolution MLP; the additive
  attention uses 1 x 1 projections and has no token-by-token matmul. The time
  is spread over many small depthwise convolution, batch norm and
  element-wise kernels.
- The closest measured precedents are the depthwise-separable timm CNNs:
  FP8 on `timm_mobilenetv2`, `timm_mobilenetv3` and `timm_ghostnet` was slower
  than fp16 at batch 1 (0.77x to 0.91x) and lowered ImageNet top-1, so it was
  not shipped (see their READMEs).
- NVFP4: TensorRT has no FP4 convolution.
