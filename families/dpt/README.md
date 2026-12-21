# DPT-Hybrid (MiDaS)

This family builds the Transformers DPT-Hybrid depth model
(`DPTForDepthEstimation` with `is_hybrid: true`, as in
[`Intel/dpt-hybrid-midas`](https://huggingface.co/Intel/dpt-hybrid-midas)) as one
TensorRT engine for the `image_to_relative_depth` task. A BiT ResNet stem and three
bottleneck stages feed a ViT-B/16 encoder; the DPT neck fuses BiT stages 1-2
with two ViT layers, and the head predicts relative inverse depth (MiDaS units,
larger is nearer) for every pixel of the input image.

```sh
trtmc build Intel/dpt-hybrid-midas -o dpt-hybrid-midas.bundle
trtmc depth dpt-hybrid-midas.bundle --image photo.jpg
```

The default precision is fp16; `--precision fp32` builds the checkpoint's own
float32 engine (TF32 off). The fp16 engine is about 5x faster (B200 / B300,
TensorRT 11.4, batch 1: 1.72 / 1.69 ms against 9.00 / 8.65 ms) and its
depth maps stay within 0.4 % of the float32 model on held-out images (see
Accuracy). Batch is 1. The checkpoint ships only `pytorch_model.bin`, so the
build needs torch 2.10 or later (earlier versions can run code from a crafted file
even with `weights_only=True`); it is read with `weights_only=True`.

Public C11 and C++17 callers select `image_to_relative_depth` v1.0. It takes one
interleaved RGB image (UInt8 in [0, 255] or Float32 in [0, 1]) and returns
an owned [H, W] map on the original image grid. Larger MiDaS scores indicate nearer points.
The task has no per-request configuration, batching or streaming. Rebuild
bundles whose primary task is `monocular_depth` before using this runtime.

## Image pipeline

The family reproduces the checkpoint's `DPTImageProcessor` and
`post_process_depth_estimation` in C++:

- Float32 RGB input is rounded back to 8-bit samples. UInt8 RGB input already
  contains those samples. Both are resized to 384x384 with Pillow 13's bilinear filter (fixed-point, two passes,
  the vertical pass first when the height shrinks more than twice as much as the
  width), then rescaled by 1/255 and normalized with mean and std 0.5. On the
  test image, in landscape and portrait orientation, the engine input is
  bit-identical to the processor's `pixel_values`.
- The 384x384 depth map is resized back to the input size bicubically
  (`align_corners=False`, A = -0.75), as `post_process_depth_estimation` does.

Both are adapted from Pillow and PyTorch; see `NOTICE`.

## Accuracy

`tests/test_e2e.py` compares the CLI's depth map with the official pipeline in
float32 on the CPU (`DPTImageProcessor`, `DPTForDepthEstimation`,
`post_process_depth_estimation`) on the repository's test photograph in
landscape and in portrait orientation. Errors are relative to the largest
reference depth. 1x NVIDIA B300 (two systems), CUDA 13, TensorRT 11.4, eight
builds of the fp32 engine and six of the fp16 one:

| Engine | Largest error | Mean error | Correlation | Engine call, batch 1 |
|---|---|---|---|---|
| fp32 | 2.4e-6 - 8.8e-6 | 2.0e-7 - 2.5e-7 | > 0.999999999999 | 8.7 - 11.6 ms |
| fp16 | 6.2e-3 - 3.0e-2 | 2.5e-4 - 6.1e-4 | >= 0.9999977 | 1.7 - 1.8 ms |

On 400 held-out ImageNet validation images (`clip-benchmark/wds_imagenet1k`, B200,
TensorRT 11.4), against the float32 model on the 384x384 maps, the fp16 engine has
a mean relative depth error (AbsRel) of 0.36 % and 99.94 % of the pixels within
1.25x (delta1); the float32 engine 0.06 % and 99.99 %.

The fp16 builds pick different kernels, and their largest error on the landscape
input moves between 1.1e-2 and 3.0e-2. For scale, the official model's
own float32 run on the GPU differs from its CPU run by up to 5.5e-6, and its
float16 run by up to 6.2e-3 (mean 2.8e-4 - 5.3e-4, compared on the 384x384
maps). On those maps the fp16 engine matches the official float16 run up to the
99th percentile (1.7e-3 against 1.5e-3); its largest errors, on about 0.1 % of
the pixels, are two to five times larger. They build up across the ViT encoder
and the neck: running one stage or the head in fp32 removes at most half of
them, so the engine stays fp16 throughout.

The bounds were also checked against known-wrong outputs: twelve plausible
porting mistakes injected into the float32 reference (resize filter,
normalization, rescale factor, channel order, BiT stem padding and
weight-standardization epsilon, ViT taps, GELU form, LayerNorm epsilon, fusion
and output interpolation), each on both inputs. The fp32 bounds (largest error
1e-4, mean 1e-5, correlation 0.999999) reject all 24 outputs, none of which
errs by less than 6.3e-4 (largest) or 4.9e-5 (mean). The fp16 bounds (0.05,
0.002, 0.99999) leave the fp16 engine at least 1.7 times its measured errors
and reject 16; the four mistakes they pass (rescale 1/256,
weight-standardization epsilon, tanh GELU, LayerNorm epsilon) err less than
fp16 rounding does, and the fp32 case, which runs in premerge, rejects them.

## FP8 quantization study (not shipped)

FP8 self-quantization of the ViT encoder was built and measured against the fp16
default, but is not shipped: every recipe changes the depth maps 5x to 12x more
than fp16 does. Recipe: per-tensor FP8 weights (amax / 448) and static activation
scales from ModelOpt `FP8_DEFAULT_CFG` (max) on 200 ImageNet validation images,
fp16 Dequantize, on the fp16 graph; BiT, neck and head not quantized. Quality on
150 held-out ImageNet images against the float32 model (384x384 maps, B300,
TensorRT 11.4); speed is the engine call at batch 1 against the fp16 engine:

| Projections in FP8 | Count | AbsRel | delta1 | Speed B300 | Plan |
|---|---|---|---|---|---|
| none (fp16 default) | 0 | 0.43 % | 99.91 % | 1.00x | 239 MiB |
| all (q, k, v, o, fc1, fc2) | 72 | 5.36 % | 95.94 % | 1.06x (B200 1.02x) | 159 MiB |
| MLP (fc1, fc2) | 24 | 4.37 % | 97.43 % | 1.06x | 185 MiB |
| attention (q, k, v, o) | 48 | 3.55 % | 97.70 % | 1.01x | 213 MiB |
| q, k, v | 36 | 2.32 % | 98.78 % | 0.99x | 219 MiB |
| fc1 | 12 | 3.17 % | 98.46 % | 1.05x | 212 MiB |
| all but fc2 | 60 | 4.63 % | 97.02 % | 1.05x | 185 MiB |
| layers 2 to 9 only | 48 | 4.66 % | 96.82 % | - | - |

Larger activation scales (x2, x3, x5 the calibrated ones) give 5.1 % to 5.8 %
AbsRel, so the loss is not clipping of rare large activations but the 8-bit
resolution of the ViT activations, which the dense depth head turns into
visible depth changes (delta1 below 99 % for every useful subset). On the E2E
photograph the full recipe has a mean error of 9.3e-3 of the largest depth
against 4.5e-4 for fp16. No build gave a non-finite value.

## Not supported

- DPT checkpoints other than DPT-Hybrid: the ViT-only `dpt-large`, and BEiT,
  DINOv2 or Swin backbones. The build refuses them by name.
- `DPTForSemanticSegmentation`, `add_projection`, batch norm in the fusion units,
  other image-processor settings (aspect-ratio-preserving resize, other
  resampling filters, padding).
- Other input resolutions: images of any size are resized to the checkpoint's
  384x384, and the position embeddings are not interpolated.
- Batch sizes above 1, quantization, tensor parallelism.

## Tests

```sh
cmake --build build --target trtmc trtmc_backend_trt trtmc_model_dpt test_dpt_image_ops test_dpt_pipeline
ctest --test-dir build --output-on-failure -R '^dpt_'
TRTMC_BINARY="$PWD/build/trtmc" TRTMC_RUNTIME_ROOT="$PWD/build" TRTMC_NATIVE_BUILD_DIR="$PWD/build" \
  PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/dpt/tests --e2e-model dpt -q
```

`test_dpt_image_ops` checks the resize against Pillow byte for byte, the whole
preprocessing against `DPTImageProcessor` bit for bit, and the bicubic resize
against torch, with goldens from `tests/cpp/generate_image_ops_goldens.py`.
`test_dpt_pipeline` checks, with a stand-in engine, that the runtime refuses a
malformed `runtime.json`, an engine whose inputs or outputs differ from it, and
a non-finite depth map. The checkpoint E2E also runs both standalone SDK consumers.
The C11 consumer sends UInt8 RGB, and the C++17 consumer sends normalized Float32
RGB. The C11 consumer releases its model handle before reading the result. The
C++17 result retains its model after the caller’s model wrapper goes out of scope.
Both compare the full raster against the same official reference and thresholds as the CLI.
`tests/test_support.py` covers identity, the default
task, the resolved geometry, every refused configuration value and the E2E case
selection. `tests/test_graph.py` checks on the GPU that the attention scales Q
before the score product, and runs it in fp16 on scores whose unscaled product
passes fp16's 65504.
