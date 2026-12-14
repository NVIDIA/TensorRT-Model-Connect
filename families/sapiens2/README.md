# Sapiens2 pose

This family builds `facebook/sapiens2-pose-1b` at revision
`f5fed8b97b99698d5eea1d14ff0855d0b4c3f000` as FP32 TensorRT keypoint detection.
The native `IKeypointDetection` Task accepts interleaved RGB floats in [0,1] and
up to sixteen source-image regions in `[left, top, width, height]` form. An empty
region list selects the whole image. Source dimensions must be between 2 and
8192 pixels, and supplied regions must fit inside the source image.

The family uses the published padded, aspect-corrected crop at 1024x768,
including bilinear downsampling, bicubic upsampling and ImageNet normalization.
Its CPU preprocessing preserves the upstream FP32 grid arithmetic. TensorRT
executes the complete 40-layer pose model, including register tokens, 2D rotary
GQA and the instance-normalized head, followed by Gaussian blur and DARK
subpixel refinement. Returned points have positive raw confidence scores, with
source-space coordinates and the checkpoint's labels 0..307. The zero score
threshold matches the selected upstream postprocessing option.

```bash
trtmc detect-keypoints model.bundle --image person.png --regions regions.json
```

For the E2E test, cache the pinned checkpoint or point
`TRTMC_SAPIENS2_MODEL_DIR` at its local directory. Set `TRTMC_RUNTIME_ROOT`
to the native runtime directory, and configure the helper build with
`TRTMC_BUILD_TESTS=ON`. If that build tree is separate from the runtime,
set `TRTMC_NATIVE_BUILD_DIR`.

```bash
python -m pytest families/sapiens2/tests --e2e-model sapiens2 -q
```

`regions.json` contains an array of source-pixel rectangles. Omit `--regions`
to use the full image. The native runtime processes regions sequentially at
batch size one. It validates the complete request before running an engine.
FP16, quantization, parallel execution, alternate crop resolutions, video and
text options, KV caches and flip augmentation are unsupported.

Tests compare upstream intermediate tensors, Gaussian/DARK decoding, exact
checkpoint weight conversion, CPU crop pixels, coordinates and scores on a
natural person image, multiple regions, both resize modes, repeated requests,
rejection recovery and the CLI. See `tests/data/README.md` for the fixture source.
Plans and validation artifacts are external to the source branch.
