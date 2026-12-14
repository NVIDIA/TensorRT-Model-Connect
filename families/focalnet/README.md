# FocalNet Tiny image classification

This family runs [microsoft/focalnet-tiny](https://huggingface.co/microsoft/focalnet-tiny) on one GPU with TensorRT. It serves the `image_to_class_scores` task in FP32 and returns 1,000 ImageNet logits with their labels.

```bash
python -m tensorrt_model_connect build microsoft/focalnet-tiny --revision 20d638e48e9b0f915874420a937b55f0a104f85c --precision fp32 --output focalnet.bundle
trtmc classify focalnet.bundle --image image.png
```

Use the snapshot pinned in `tests/manifests/focalnet-tiny.json` for parity. The native runtime performs shortest-edge bilinear resize and center crop before normalizing RGB pixels. The E2E test compares the whole logit vector and the winning class with the Transformers classifier. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test image.
