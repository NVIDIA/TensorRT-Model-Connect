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

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) self-quantizes the original
checkpoint at build time; the default stays `--quantization none`. No FP8 or NVFP4
FocalNet checkpoint exists on the Hub, and no official quantization config.

| Choice | Decision |
|---|---|
| Quantized | `mlp.fc1` and `mlp.fc2` of all 12 blocks (24 projections), as 1x1 convolutions with an FP8 weight and a static FP8 input |
| fp16 | patch embedding, focal modulation (`projection_in`, depthwise focal convolutions, `projection_context`, `projection_out`), downsampling, layer norms, classifier |
| Weight scale | per tensor, `amax / 448` of the original weight, at build time; FP8 weights are not stored |
| Activation scale | static, per tensor; ModelOpt `FP8_DEFAULT_CFG` (max calibration) over 500 ImageNet validation images (`calibrate_fp8_scales.py`), stored in `fp8_activation_scales.json` for this checkpoint; no scale above 20x the median of its kind |
| Dequantize type | fp16; no non-finite logit on 1,000 held-out images |
| Refused | FP32 precision, another checkpoint (no scales), an already quantized checkpoint, other `--quantization` values |

Quantizing the focal modulation projections too made the engine 4% to 5% faster but
moved the top class of 2.3% of the images away from Transformers (worst logit cosine
0.75), so they stay fp16.

TensorRT 11.5, batch 1, the same 1,000 held-out ImageNet images as above:

| Item | fp16 (default) | FP8 |
|---|---|---|
| Latency B200, eager / CUDA graph | 0.569 / 0.499 ms | 0.553 / 0.480 ms (1.03x / 1.04x) |
| Latency B300, eager / CUDA graph | 0.725 / 0.475 ms | 0.796 / 0.459 ms (0.91x / 1.03x) |
| Plan size | 56.2 MiB | 40.5 MiB (-28%) |
| Top-1 accuracy (Transformers FP32: 82.0%) | 81.9% to 82.0% | 81.7% to 82.1% |
| Top class equal to Transformers | 99.9% to 100% | 98.9% to 99.1% |
| Mean KL to Transformers / worst logit cosine | 6e-6 / 0.9985 | 1.0e-3 / 0.9916 |
| Non-finite logits | 0 | 0 |

The B300 eager time is bound by enqueue on the CPU (FP8 adds Quantize layers); under
a CUDA graph FP8 is faster on both GPUs. The plan inspector shows 36 layers with FP8
inputs (the 24 projections and their fused Quantize kernels).

The premerge case `focalnet-tiny-fp8` builds the FP8 bundle and runs the native
runtime on the test image with its own bounds: largest logit error 0.3 and logit
cosine 0.995 against Transformers FP32 (measured 0.09 to 0.12 and 0.9990 to 0.9992 on
B200 and B300). With every activation scale x0.3 the error is 0.61 and the cosine
0.981 to 0.983, with x0.1 6.35 and 0.48: both fail.
