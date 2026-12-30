# SAM3 LiteText image segmentation

This family owns `vil-uob/sam3-litetext-s0`, revision
`b09766e54f5d2eba021119ec7feff13e74c0f8fc`, through
`ITextPromptedSegmentation` and `trtmc segment-prompted --prompt`.

The profile accepts one 1008×1008 RGB image and an English object label
containing ASCII letters and whitespace. Labels must fit 32 tokens including
BOS and EOS. The native CLIP byte BPE applies lowercase and whitespace splitting;
other characters are rejected. All image, MobileCLIP RepMixer, text attention,
DETR and mask math runs through TensorRT. `--precision fp16` is the default and
`--precision fp32` builds the previous all-FP32 bundle (see Precision).
`--quantization fp8` runs the text encoder projections in FP8 (see FP8
quantization); the default stays `none`. The family has no tracking session or
custom CUDA helper kernels.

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

## FP8 quantization

`--quantization fp8` quantizes the text encoder of the pinned checkpoint at
build time. The image backbone and the detector core plans are the same as in
the default bundle. No FP8 or NVFP4 checkpoint of SAM3 LiteText exists and no
official quantization config exists for it; the recipe follows the public
ModelOpt and Edge-LLM guidelines for text encoders (attention and MLP linears
quantized; embeddings, norms and convolutions kept) and for multi-tower models
(the image tower kept in high precision when FP8 loses quality).

### Summary

TensorRT 11.5.0.63, batch 1, against the `fp16` default bundle:

| Item | default (`fp16`) | `fp16` + FP8 text | FP8 vs default |
|---|---|---|---|
| Request (text + image + core), B200 / B300 | 12.53 / 14.46 ms | 12.28 / 14.17 ms | 1.02x / 1.02x |
| Text plan time, B200 / B300 | 0.560 / 0.478 ms | 0.277 / 0.259 ms | 2.02x / 1.85x |
| Text plan size | 161.8 MiB | 126.3 MiB | -22% |
| Bundle size (all plans) | 1241.2 MiB | 1205.7 MiB | -2.9% |
| Mask IoU vs PyTorch fp32 (mean, 361 pairs), B200 / B300 | 0.99685 / 0.99935 | 0.99338 / 0.99350 | -0.0035 / -0.0059 |
| Non-finite outputs | 0 | 0 | none |

The text encoder is 4% of a request, so the gain of the whole request is small;
the text plan itself is twice as fast and 22% smaller. The remaining 126 MiB are
mostly the 49408 x 512 token embedding table, which stays unquantized.

### Recipe

| Choice | Decision |
|---|---|
| Quantized (the 4 attention blocks, text layers 1 to 4) | `self_attn` q, k and v (one shared Quantize on the layer-norm output), `self_attn.out_proj`, `mlp.fc1`, `mlp.fc2` |
| Kept in the plan precision | the two RepMixer convolution blocks (text layers 0 and 5: depthwise and 1x1 convolutions, batch norms, layer scales), token and position embeddings, layer norms, the attention matmuls and `text_projection` |
| Not quantized | the image plan and the detector core plan (see Why the other plans stay) |
| Graph | `activation -> Quantize -> Dequantize(fp16) -> MatMul`, weight `FP8 constant -> Dequantize(fp16)` |
| Weight scale | per tensor, amax / 448, at build time (no FP8 weights are stored) |
| Activation scale | static, per tensor; max calibration of every quantized projection input on the PyTorch model (fp32) with 290 prompts (the 80 COCO object names, each also with an adjective and in a context phrase, plus 8 longer noun phrases; `calibrate_fp8_scales.py`), padded to 32 tokens; no image is needed |
| Outlier rule | a scale above 20x the median of the same projection stays in the plan precision (`null` in the file); measured: no outlier (largest ratio 1.7x, `layers.4.mlp.fc2`) |
| Scale file | `fp8_activation_scales.json`, keyed by the text config plus two weight sums, so another checkpoint cannot reuse the table; a missing projection is an error |
| Checks | an unsupported quantization scheme and a scale table that does not match the model config are refused |

### Method

- GPUs: B200 and B300, one GPU per job, TensorRT 11.5.0.63. Both bundles are
  built through the family `build()`; every plan is timed in its own CUDA graph,
  10 to 100 replays per sample, 9 interleaved rounds, median.
- Quality: PyTorch fp32 `Sam3LiteTextModel` (Transformers 5.19.0) on the same
  preprocessed pixels and tokens; 100 held-out COCO validation images give 361
  prompt and image pairs (261 present and absent category prompts, 100 noun
  phrases that are not calibration prompts) and 626 reference instances. Masks
  are compared by query slot after sigmoid and bilinear resizing to the image
  size; score = sigmoid(logit) x sigmoid(presence), kept above 0.5.
- Non-finite scan: the 361 pairs and five stress images (noise with standard
  deviation 1, 3 and 10, all black, all white) with three prompts each.

### Results

Quality against PyTorch fp32, 361 pairs, 626 instances (the default and the FP8
bundle built in the same job):

| GPU | Build | mask IoU mean (p5) | IoU >= 0.9 | semantic IoU | box IoU | score abs err |
|---|---|---|---|---|---|---|
| B200 | default | 0.99685 (0.9962) | 0.9968 | 0.99951 | 0.99635 | 0.0043 |
| B200 | FP8 text | 0.99338 (0.9950) | 0.9936 | 0.99720 | 0.99282 | 0.0088 |
| B300 | default | 0.99935 (0.9976) | 1.0000 | 0.99956 | 0.99861 | 0.0017 |
| B300 | FP8 text | 0.99350 (0.9944) | 0.9936 | 0.99735 | 0.99304 | 0.0086 |

On both GPUs 3 of the 626 instances fall below IoU 0.5; they are near-threshold
instances of the same three pairs. No non-finite output on the 361 pairs or on
the five stress images with three prompts each.

The premerge case `sam3-litetext-s0-fp8` (`tests/manifests/sam3-litetext-s0-fp8.json`,
native runtime against the Transformers reference) uses tighter thresholds than
the default cases (score error <= 0.001, box error <= 0.15 px, mask IoU >= 0.998),
so that an FP8 build with wrong activation scales fails:

| GPU | Build | mask IoU | score abs error | box error (px) | Result |
|---|---|---|---|---|---|
| B200 | FP8 | 0.99942 | 4.1e-04 | 0.047 | pass |
| B300 | FP8 | 0.99940 | 3.4e-04 | 0.042 | pass |
| B200 | FP8, activation scales x0.1 | - | 4.9e-02 | 0.627 | fail |
| B300 | FP8, activation scales x0.1 | - | 4.9e-02 | 0.665 | fail |
| B200 | FP8, activation scales x0.3 | - | 6.8e-03 | 0.411 | fail |
| B300 | FP8, activation scales x0.3 | - | 7.0e-03 | 0.420 | fail |

### Why the other plans stay

- Image plan (about 71% of a request): static per-tensor FP8 of its
  projections lowers the mask IoU against PyTorch from 0.9968 to 0.9660 for
  1.17x on that plan, and no subset of the projections keeps the quality
  (B200, TensorRT 11.5, 361 pairs, default text plan):

| FP8 projections of the image plan | image ms | request ms | mask IoU | IoU >= 0.9 |
|---|---|---|---|---|
| none (default) | 8.82 | 12.49 | 0.99685 | 0.9968 |
| `fc2` | 8.13 | 11.98 | 0.97922 | 0.9808 |
| `fc1` + `fc2` | 7.76 | 11.74 | 0.96796 | 0.9697 |
| q/k/v + `fc1` + `fc2` | 7.54 | 11.52 | 0.96604 | 0.9623 |

- Detector core plan (about 27% of a request after the fp16 default): 470 small
  kernels at width 256, already partly fp16; its projections are GEMVs over 200
  queries and 5184 image tokens, where FP8 has no GEMM to win.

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
the `fp32`, the `fp16` and the FP8 bundle, repeated requests, invalid requests, recovery
and CLI output. They make no dataset
segmentation accuracy or performance claim. The car image is a family-local copy
of the repository's SAM3 image fixture.
