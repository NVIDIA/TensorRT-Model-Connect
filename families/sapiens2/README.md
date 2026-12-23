# Sapiens2 pose

This family builds `facebook/sapiens2-pose-1b` at revision
`f5fed8b97b99698d5eea1d14ff0855d0b4c3f000` as fp16 (default) or FP32 TensorRT
keypoint detection.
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
Quantization, parallel execution, alternate crop resolutions, video and text
options, KV caches and flip augmentation are unsupported.

## Precision

`--precision fp16` (the default) runs the patch embedding, the attention and
MLP projections, the attention itself and the head convolutions in fp16.
The residual stream, all RMS and instance normalization statistics and the
engine inputs and outputs stay FP32: on real images the residual stream
reaches about 5e3, where fp16 keeps only two to three significant digits.
`--precision fp32` builds the previous FP32 engine.

Pose engine only, one 1024x768 crop, TensorRT 11.5, median of 30 runs:

| GPU | FP32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 269.3 ms | 17.2 ms | 15.6x |
| B300 | 252.5 ms | 17.0 ms | 14.8x |

The plan shrinks from 5802 MiB to 2917 MiB. On 48 held-out COCO 2017
validation person crops (`detection-datasets/coco`, the largest person box of
each image), keypoints whose FP32 Transformers score is above 0.3 (11139
keypoints) move by 0.014 to 0.019 pixels on average and by at most 1.1 to 4.9
pixels in the source image; Transformers itself in fp16 gives 0.016 and 4.2.
Low-score keypoints have flat heatmaps whose maximum can jump: 1.5% of all
keypoints move by more than 2 pixels (Transformers fp16: 1.0%, bf16: 3.5%).
No output is non-finite. The fp16 E2E case checks the keypoints whose
reference score is at least 0.3 and every score.

Tests compare upstream intermediate tensors (FP32 to 5e-5; fp16 by relative
error, also with a residual stream above the fp16 range), Gaussian/DARK
decoding, exact checkpoint weight conversion, CPU crop pixels, coordinates and
scores on a natural person image, multiple regions, both resize modes, repeated
requests, rejection recovery and the CLI. See `tests/data/README.md` for the fixture source.
Plans and validation artifacts are external to the source branch.
