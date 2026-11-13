# ZoeDepth NYU/KITTI

This owner builds `Intel/zoedepth-nyu-kitti` revision
`f364d4c7936e91f465abba182208dd68142bf0ca` for FP32 monocular metric depth.
It implements the BEiT backbone, relative-position-table interpolation, DPT
readout/fusion, transformer domain classifier, both unnormalized bin-attractor
heads and conditional log-binomial depth distribution using TensorRT math.
The classifier chooses the NYU or KITTI head independently for each image.
The native family implements the existing `IMonocularDepth` interface and the
`trtmc depth` CLI. It does not synthesize camera intrinsics or 3D points.

The initial profile has batch one and processed RGB dimensions 384×512.
Preprocessing retains the checkpoint's reflect padding, aspect-preserving
nearest-multiple-of-32 geometry, bilinear resize with aligned corners, and
normalization. Images whose published preprocessing produces another shape
are rejected. Typical 384×512 and 480×640 images fit the profile. Public input
pixels are HWC floats in [0,1]. Output is a metric depth map at the original
image resolution, with the upstream bicubic resize and padding removal.
Inference has no Python or PyTorch dependency.

```bash
trtmc build /path/to/zoedepth-nyu-kitti -o model.bundle \
  --family zoedepth --task monocular_depth --precision fp32
trtmc depth model.bundle --runtime-root /path/to/runtime --image image.png
```

Validation uses the unmodified Transformers 5.3.0 FP32 eager reference.
Small rectangular models compare BEiT taps, fusion, classifier logits and
both routing choices at 5e-5 absolute/relative tolerance. Native pre/post
processing is checked independently against the published image processor.
Real checkpoint tests compare every output pixel for multiple images,
different source resolutions, repeated calls, rejection recovery and CLI
execution at the manifest's fixed tolerances.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/zoedepth/tests --e2e-model zoedepth -q
```
