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
