# FocalNet Tiny image classification

This family runs [microsoft/focalnet-tiny](https://huggingface.co/microsoft/focalnet-tiny) on one GPU with TensorRT. It serves the `image_to_class_scores` task in fp16 by default (`--precision fp32` keeps the FP32 engine) and returns 1,000 ImageNet logits with their labels. The engine input pixels and output logits are FP32 in both precisions.

```bash
python -m tensorrt_model_connect build microsoft/focalnet-tiny --revision 20d638e48e9b0f915874420a937b55f0a104f85c --output focalnet.bundle
trtmc classify focalnet.bundle --image image.png
```

Use the snapshot pinned in `tests/manifests/` for parity. The native runtime performs shortest-edge bilinear resize and center crop before normalizing RGB pixels. The E2E test compares the whole logit vector and the winning class with the Transformers classifier. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test image.

## Precision

fp16 is the default: 2.6x to 3.8x faster than FP32 at the same accuracy. TensorRT
11.5, batch 1; 1,000 held-out ImageNet validation images; logits compared with the
Transformers FP32 model (top-1 accuracy 82.0% on these images):

| Item | FP32 | fp16 (default) |
|---|---|---|
| Latency B200, eager / CUDA graph | 2.034 / 1.940 ms | 0.569 / 0.499 ms |
| Latency B300, eager / CUDA graph | 1.899 / 1.825 ms | 0.725 / 0.475 ms |
| Plan size | 109.4 MiB | 56.2 MiB |
| Top-1 accuracy | 82.0% | 81.9% to 82.0% |
| Top class equal to Transformers | 100% | 99.9% to 100% |
| Mean KL to Transformers / largest logit error | 4e-8 / 0.007 | 6e-6 / 0.22 |
| Non-finite logits | 0 | 0 |

The fp16 E2E case (`focalnet-tiny-fp16`) bounds the logit error (0.1) and cosine
(0.9999) of the test image with its own limits; measured 0.005 and 0.999998. The FP32
case keeps the FP32 bounds.
