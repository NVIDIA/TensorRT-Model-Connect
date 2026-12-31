# ZoeDepth NYU/KITTI

This owner builds `Intel/zoedepth-nyu-kitti` revision
`f364d4c7936e91f465abba182208dd68142bf0ca` for monocular metric depth, in fp16
by default (see [Precision](#precision)) or FP32.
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
PYTHONPATH=core/builder:. python -m tensorrt_model_connect build /path/to/zoedepth-nyu-kitti -o model.bundle \
  --family zoedepth --task monocular_depth
trtmc depth model.bundle --runtime-root /path/to/runtime --image image.png
```

## Precision

The default build is fp16. The BEiT backbone (projections, attention, GELU and
the residual stream) and the DPT readout, reassemble and fusion stages run in
fp16. The patch embedding, every layer norm's statistics, the domain classifier
and both bin-attractor metric heads stay float32, and the engine still reads
float32 pixels and writes float32 depth, so the runtime and the bundle format do
not change. `--precision fp32` builds the previous engine. With the heads in
fp16 as well the engine is about 0.8 ms faster but writes non-finite depth for
some real images, so they stay float32.

TensorRT 11.5.0.63, engine GPU time per call (median of 7 rounds of 50 calls),
384x512 processed image:

| Build | B200 | B300 | Plan |
|---|---|---|---|
| FP32 | 25.35 ms | 24.43 ms | 1366 MiB |
| fp16 (default) | 9.65 ms (2.63x) | 9.54 ms (2.56x) | 687 / 691 MiB |

Quality on 150 ImageNet validation images that the published preprocessing
maps to 384x512 (`clip-benchmark/wds_imagenet1k` test shards), against the FP32
Transformers model, on the predicted depth before post-processing:

| Engine | AbsRel mean (worst image) | delta1 (worst image) | Same NYU/KITTI head | Non-finite |
|---|---|---|---|---|
| FP32 | below 0.0001% | 100% | 150 / 150 | 0 |
| fp16 B200 | 0.064% (0.18%) | 99.9993% (99.987%) | 150 / 150 | 0 |
| fp16 B300 | 0.066% (0.18%) | 99.999% (99.978%) | 150 / 150 | 0 |

delta1 is the share of pixels within 1.25x of the reference. The largest
backbone activation is about 880 and the largest fusion activation about 3500,
far below the fp16 limit of 65504. White, black, mid-gray and noise images also
give finite depth.

Validation uses the unmodified Transformers 5.3.0 FP32 eager reference.
Small rectangular models compare BEiT taps, fusion, classifier logits and
both routing choices at 5e-5 absolute/relative tolerance. Native pre/post
processing is checked independently against the published image processor.
Real checkpoint tests compare every output pixel for multiple images,
different source resolutions, repeated calls, rejection recovery and CLI
execution at the manifest's fixed tolerances.

From the repository root, start with the
[source build environment](../../website/docs/getting-started/source-build.md).
Install the family build and test dependencies and fetch the pinned snapshot
before running the offline test.

```bash
python -m pip install -r families/zoedepth/requirements.txt -r families/zoedepth/tests/requirements.txt
hf download Intel/zoedepth-nyu-kitti --revision f364d4c7936e91f465abba182208dd68142bf0ca
cmake -S . -B build -DTRTMC_BUILD_TESTS=ON
cmake --build build --target trtmc trtmc_backend_trt trtmc_model_zoedepth zoedepth_preprocess zoedepth_e2e
export TRTMC_RUNTIME_ROOT="$PWD/build"
PYTHONPATH=core/builder:apps/benchmark:. HF_HUB_OFFLINE=1 python -m pytest \
  families/zoedepth/tests --e2e-model zoedepth -q
```

An explicit `TRTMC_ZOEDEPTH_MODEL_DIR` supports local comparisons. Its
checkpoint revision is recorded as unverified.

## FP8 quantization study (not shipped)

No FP8 or NVFP4 checkpoint of ZoeDepth exists, so FP8 self-quantization of the
fp16 build was measured with TensorRT 11.5.0.63 and is not shipped:
`--quantization fp8` stays refused.

Recipe measured (the public ViT recipe: every encoder linear, per tensor):
FP8 e4m3 weights with one scale per tensor (`amax / 448`) computed at build
time, static per-tensor activation scales (`max(abs(input)) / 448`, recorded
with forward pre-hooks on the FP32 Transformers model over 200 ImageNet
validation images, disjoint from the 150 evaluation images), Quantize and
Dequantize in fp16 in front of each GEMM, query, key and value sharing one
Quantize. Quantized projections are chosen from the 24 BEiT layers; the DPT
neck convolutions, the patch embedding and the heads stay fp16 / float32 as in
the default build. Same images, metrics and timing as in
[Precision](#precision):

| FP8 projections (24 layers) | GEMMs | AbsRel mean (worst image) | delta1 | Same head | B200 | B300 | Plan |
|---|---|---|---|---|---|---|---|
| none (fp16 default) | 0 | 0.066% (0.18%) | 99.999% | 150 / 150 | 9.65 ms | 9.54 ms | 691 MiB |
| q, k, v, attention output, fc1, fc2 | 144 | 5.3% (338%) | 98.7% | 148 / 150 | 9.43 ms (1.02x) | 9.08 ms (1.05x) | 406 MiB |
| q, k, v, fc1, fc2 | 120 | 3.0% (332%) | 99.3% | 149 / 150 | 9.44 ms (1.02x) | 9.08 ms (1.05x) | 428 MiB |
| fc1, fc2 | 48 | 2.8% (330%) | 99.3% | 149 / 150 | 9.51 ms (1.01x) | 9.15 ms (1.04x) | 499 MiB |
| all of the first row and the 4 readout projections | 148 | 5.5% (343%) | 98.7% | 148 / 150 | - | 9.03 ms (1.06x) | 398 MiB |

Why it is not shipped: the speed gain is at most 6% (the BEiT GEMMs are a
small part of the call next to the DPT fusion and the metric heads), while the
depth error grows 40x to 80x over fp16 and, on 1 to 2 of 150 images, the FP8
domain classifier picks the other dataset head (NYU instead of KITTI or the
reverse), which changes the whole depth map by about 3x (worst image AbsRel
above 300%). Even the MLP-only recipe flips one image. No build gave a
non-finite value on the evaluation images or on white, black, mid-gray and
noise inputs. NVFP4 was not measured: it is lossier than FP8, and TensorRT has
no NVFP4 path for the convolutions of the neck.
