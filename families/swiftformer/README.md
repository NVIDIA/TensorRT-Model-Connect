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
