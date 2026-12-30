# Google BiT-50 image classification

The BiT family builds [google/bit-50](https://huggingface.co/google/bit-50)
(`BitForImageClassification`) as a single-GPU TensorRT FP32 bundle. The
`image_to_class_scores` Task accepts packed RGB images and returns 1,000 logits
and their checkpoint labels. The native pipeline resizes the shortest edge and
center-crops to 448 × 448 using Pillow-compatible bilinear filtering.

The builder needs PyTorch 2.10 or newer to read the checkpoint state dict.
The reference test uses the repository-pinned Transformers release.
The graph implements preactivation residual blocks with group normalization and
per-output weight standardization. The builder computes standardized weights
on the host with float64 intermediate values and stores FP32 constants. The
engine uses FP32 for normalization, residual arithmetic and spatial pooling.

Run the offline reference case from the repository root with the pinned
checkpoint in the local Hub cache. This example uses the native build tree
configured with `cmake -B build` and built with the `trtmc`,
`trtmc_backend_trt`, and `trtmc_model_bit` targets.

```bash
export TRTMC_BINARY="$PWD/build/trtmc"
export TRTMC_RUNTIME_ROOT="$PWD/build"
HF_HUB_OFFLINE=1 PYTHONPATH=core/builder:. \
  python -m pytest families/bit/tests/test_e2e.py --e2e-testcase bit-50 -q
```

The test image is listed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

See [NOTICE](NOTICE) for the origin and license of the resize implementation.

## FP8 quantization (not shipped)

`--quantization` accepts only `none`, and FP8 was not measured, because the
FP8 recipe used by other families (FP8 Quantize and Dequantize in front of the
linear-layer GEMMs) does not reach the compute of this model. BiT-50 has about
25.5M parameters; almost all of its compute is convolution with per-output
weight standardization and group normalization, and the only matrix multiply
is the 1,000-class head (2.0M parameters, one row per image). No FP8 or NVFP4
checkpoint of BiT-50 is published.

The family builds FP32 only. A 16-bit build is the first step to a faster
engine; FP8 convolution would then need its own speed and accuracy study
against the FP32 top-1 and logit checks of the E2E case.
