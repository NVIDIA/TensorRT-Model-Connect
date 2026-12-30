# SAM3 LiteText image segmentation

This family owns `vil-uob/sam3-litetext-s0`, revision
`b09766e54f5d2eba021119ec7feff13e74c0f8fc`, through
`ITextPromptedSegmentation` and `trtmc segment-prompted --prompt`.

The profile accepts one 1008×1008 RGB image and an English object label
containing ASCII letters and whitespace. Labels must fit 32 tokens including
BOS and EOS. The native CLIP byte BPE applies lowercase and whitespace splitting;
other characters are rejected. All image, MobileCLIP RepMixer, text attention,
DETR and mask math runs through TensorRT. `--precision fp16` is the default and
`--precision fp32` builds the previous all-FP32 bundle (see Precision). The
family has no tracking session or custom CUDA helper kernels.

Results retain the processor's query order, use score threshold 0.3 and binary
mask threshold 0.5, and scale XYXY boxes to the input image. The native postprocess
applies sigmoid before bilinear mask resizing, matching the published processor.
Other input sizes, geometry prompts, batching, tracking and sharding are outside
this profile.

```sh
trtmc segment-prompted model.bundle --image square-1008.png --prompt car
```

## Precision

| Plan | `fp16` (default) | `fp32` |
|---|---|---|
| Image backbone (`vision.plan`) | ViT blocks (projections, attention, GELU, layer norms, residual stream) and the feature pyramid in fp16; patch embedding, position embedding, pre-norm and the plan outputs fp32 | everything fp32, TF32 disabled |
| Text encoder (`text.plan`) | unchanged: fp32 with TF32 disabled (0.5 ms, 4% of a request) | same |
| Detector core (`core.plan`) | fp32 projections and residual stream with fp16 attention cores and fp16 DETR encoder MLP; the remaining fp32 GEMMs may use TF32 | everything fp32, TF32 disabled |

Plan inputs and outputs stay fp32 for both precisions, so the runtime and the
bundle format do not change.

Measured on TensorRT 11.5.0.63, batch 1, one request = text + image + core plans,
each plan captured in its own CUDA graph, median of 9 interleaved rounds:

| GPU | `fp32` request (ms) | `fp16` request (ms) | Speedup | Image fp32 / fp16 | Core fp32 / fp16 | Text |
|---|---|---|---|---|---|---|
| B200 | 142.77 | 12.49 | 11.4x | 126.63 / 8.82 | 15.49 / 3.35 | 0.49 |
| B300 | 136.62 | 14.46 | 9.4x | 120.91 / 10.83 | 15.08 / 2.99 | 0.48 |

Most of the gain is the image backbone: its 1008-pixel grid runs 3969 tokens
through 12 ViT blocks, and the fp32 plan has no Tensor Core GEMM at all.

Plan size: image 1863.8 to 996.7 MiB, core 97.1 to 82.7 MiB; bundle 2122.8 to
1241.2 MiB.

Quality against PyTorch fp32 `Sam3LiteTextModel` (Transformers 5.19.0) on 361
held-out prompt and image pairs of the COCO validation set (100 images, 261
present and absent category prompts, 100 noun phrases), 626 reference
instances, compared by query slot:

| GPU | Build | mask IoU mean (p5) | IoU >= 0.9 | semantic IoU | box IoU | score abs err | same instance count |
|---|---|---|---|---|---|---|---|
| B200 | fp32 | 0.999999 (1.0000) | 1.000 | 1.000000 | 0.999998 | 0.0000007 | 1.000 |
| B200 | fp16 | 0.99685 (0.9962) | 0.9968 | 0.99951 | 0.99635 | 0.0043 | 0.994 |
| B300 | fp32 | 1.000000 (1.0000) | 1.000 | 1.000000 | 0.999998 | 0.0000007 | 1.000 |
| B300 | fp16 | 0.99888 (0.9968) | 0.9981 | 0.99948 | 0.99880 | 0.0028 | 0.992 |

The fp16 bundle keeps the same instance count on 99.2% of the pairs and 99.7%
of the instances stay above IoU 0.9; the pairs that differ are single
near-threshold instances. No non-finite output on the 361 pairs or on five
stress images (noise with standard deviation 1, 3 and 10, all black, all white)
with three prompts each.

From the repository root, use a TensorRT and CUDA development environment.
Install the builder and reference dependencies, stage the pinned checkpoint,
and build the runtime and test consumers.

```sh
python3 -m pip install -r families/sam3_lite_text/requirements.txt \
  -r families/sam3_lite_text/tests/requirements.txt
hf download vil-uob/sam3-litetext-s0 --revision b09766e54f5d2eba021119ec7feff13e74c0f8fc
cmake -S . -B build -DTRTMC_BUILD_TESTS=ON -DTRTMC_BUILD_FAMILIES=sam3_lite_text
cmake --build build --target trtmc trtmc_backend_trt trtmc_model_sam3_lite_text \
  sam3_lite_text_e2e sam3_lite_text_tokenizer
TRTMC_NATIVE_BUILD_DIR="$PWD/build" TRTMC_RUNTIME_ROOT="$PWD/build" \
  TRTMC_BINARY="$PWD/build/trtmc" PYTHONPATH=core/builder:apps/benchmark:. \
  python3 -m pytest families/sam3_lite_text/tests --e2e-model sam3_lite_text -q
```

Tests compare the native tokenizer, FP32 image/text/core
boundaries on a small model, checkpoint instance scores, boxes and mask IoU for
the `fp32` and the `fp16` bundle, repeated requests, invalid requests, recovery
and CLI output. They make no dataset
segmentation accuracy or performance claim. The car image is a family-local copy
of the repository's SAM3 image fixture.
