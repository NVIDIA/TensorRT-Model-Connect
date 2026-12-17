# Pixio image features

This family builds `LiheYoung/pixio-vith16` for the
`image_to_token_and_pooled_features` Task. The FP32 TensorRT engine returns
the complete final hidden state: eight class rows followed by the 16 × 16
patch grid, each with 1280 features. The native pipeline returns their token
roles and patch footprints, and averages the eight class rows to produce the
pooled vector from the same inference.

Preprocessing reproduces the checkpoint's bicubic resize to 256 × 256 and
ImageNet channel statistics. It resizes the complete image without cropping.
The initial path accepts one image on one GPU and the checkpoint's trained
grid. It does not expose quantization, alternate image grids, or text/video
inputs.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_pixio`, and
`test_pixio_image_preprocess` from the repository root. After caching the
manifest's pinned checkpoint, run:

```bash
ctest --test-dir /path/to/build -R '^pixio_image_preprocess$' --output-on-failure
PYTHONPATH=core/builder:apps/benchmark:. \
TRTMC_BINARY=/path/to/build/trtmc \
TRTMC_RUNTIME_ROOT=/path/to/build \
python3 -m pytest families/pixio/tests --e2e-model pixio -q
```

The two E2E cases compare all 264 × 1280 token features and the pooled vector
with the Transformers reference on asymmetric generated images. They also
check class-token counts, row-major patch order, and original-image patch
footprints. Native tests cover resizing and channel normalization; focused
Python tests reject incompatible checkpoint geometry and image transforms.
