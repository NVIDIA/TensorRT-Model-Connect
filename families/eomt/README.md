# EoMT

This family builds EoMT and EoMT-DINOv3 checkpoints and serves them through the
`image_to_semantic_segmentation` Task (`IModel` and `IImageToSemanticSegmentation`).
The CLI command is `segment`.

## What runs where

- **Engine** (one TensorRT plan, fp16 by default or fp32, strongly typed, TF32 disabled, batch 1,
  static square input; see [Precision](#precision)): patch projection, CLS and register tokens,
  ViT-Large encoder blocks with LayerScale, late query-token injection before the final
  `num_blocks` layers (supporting deterministic `attn_mask_probs` entries `<= 0` or `>= 1`),
  final LayerNorm, 3-layer MLP mask head, transposed-convolution upscale blocks with depthwise
  3x3 convolutions and LayerNorm2d, class predictor, bilinear mask upsampling to input size,
  and semantic score composition (`einsum("bqc, bqhw -> bchw", softmax(class_logits)[..., :-1],
  sigmoid(mask_logits))`). The DINOv2 path adds learned position embeddings to patch tokens.
  The DINOv3 path rotates patch queries and keys using 2D patch centers and leaves CLS,
  register, and object-query tokens unrotated. The output is `semantic_scores` with shape
  `(1, num_classes, image_size, image_size)`.
- **Runtime** (`runtime/`): `EomtImageProcessorFast`-compatible preprocessing (aspect-preserving
  ATen uint8 antialiased bilinear resize, bottom-right zero padding to input size, fused float32
  normalization), engine execution, unpadding to the resized image extent, bilinear resize
  (`align_corners=False`) back to the original image resolution, and argmax over classes.

The result returns one class ID per pixel at the original image resolution, class IDs `0..N-1`,
and `id2label` class names from `config.json`. `vocabulary_id` is empty, no ignore or background
label is claimed, and score maps are omitted because semantic scores summed over queries are
neither logits nor calibrated probabilities. There are no runtime Config fields.

Inputs are contiguous RGB images (uint8 or float32 in `[0, 1]`) up to `16384` pixels per side and
`64M` total pixels (`67,108,864`).

**Non-square padded inputs (intentional deviation from Transformers v5.2.0
`post_process_semantic_segmentation`)**: Both listed checkpoints set
`do_pad=True` (bottom-right zero padding before normalization). Transformers
v5.2.0's `EomtImageProcessorFast.post_process_semantic_segmentation` resizes the full padded
score canvas back to `(orig_h, orig_w)` without cropping the padding, which vertically
or horizontally distorts non-square masks. This family crops `semantic_scores` to the unpadded
resized extent before bilinearly resizing to `(orig_h, orig_w)`, matching
`EomtImageProcessorFast.unpad_image` (used by `post_process_panoptic_segmentation` and
`post_process_instance_segmentation`). On square images there is no padding and both paths are
identical; the E2E oracle tests this unpadded behavior directly.

See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for test-fixture asset terms and `NOTICE` for adapted resampling code.

## Supported checkpoints

| Checkpoint | Architecture | Engine input | Classes |
| --- | --- | --- | --- |
| `tue-mps/coco_panoptic_eomt_large_640` | `EomtForUniversalSegmentation` | 640 × 640 | 133 COCO |
| `tue-mps/eomt-dinov3-ade-semantic-large-512` | `EomtDinov3ForUniversalSegmentation` | 512 × 512 | 150 ADE20K |

The builder validates `config.json`, `preprocessor_config.json`, and every tensor in
`model.safetensors`: square `image_size` divisible by `patch_size`, RGB input, GELU MLP blocks
(`use_swiglu_ffn=false` or `use_gated_mlp=false`), deterministic `attn_mask_probs`
(`<= 0` or `>= 1`), and a bilinear
pad-to-square processor (`do_resize`, `do_pad`, `do_rescale`, `do_normalize`,
`do_split_image=false`). Unsupported settings are rejected with explicit errors.

## Precision

The default build is fp16; `--precision fp32` builds the previous fp32 engine (TF32 off). In fp16
the transformer matmuls, GELU and softmax, the mask and class heads and the upscale blocks run in
fp16. These stay float32: the engine input and output, the patch embedding, position add and
class, register and query tokens, the residual stream between layers, the layer-norm statistics,
the attention mask and the score composition (class softmax, mask upsampling and sigmoid and their
product).

The DINOv3 backbone has massive activations: its residual stream reaches about 1.5e5 and the
first-layer MLP output about 5e4 (fp16 max 65504). A plain fp16 build gives non-finite scores on
every image. So the residual stream stays float32, and the fp16 MLP output projection runs with its
weight and bias divided by 16 and is scaled back in float32 together with LayerScale (the same
build is used for both checkpoints).

TensorRT 11.5, batch 1 (median of 9 rounds of 50 runs):

| Checkpoint | GPU | fp32 ms | fp16 ms | Speedup | Plan fp32 / fp16 (MiB) |
|---|---|---|---|---|---|
| `coco_panoptic_eomt_large_640` | B200 | 34.5 | 3.51 | 9.8x | 1210 / 613 |
| `coco_panoptic_eomt_large_640` | B300 | 33.2 | 3.93 | 8.5x | 1210 / 616 |
| `eomt-dinov3-ade-semantic-large-512` | B200 | 21.4 | 2.37 | 9.1x | 1205 / 607 |
| `eomt-dinov3-ade-semantic-large-512` | B300 | 20.3 | 2.61 | 7.8x | 1205 / 610 |

Quality on 200 ImageNet validation images, fp16 engine against the PyTorch fp32 model (TF32 off),
labels taken on the engine output grid ("confident" = reference score >= 0.5), no non-finite output:

| Checkpoint | GPU | Confident pixels same class, mean / worst image | All pixels | mIoU | Max score error per image, mean / worst |
|---|---|---|---|---|---|
| COCO | B200 | 99.93% / 92.0% | 99.82% | 0.980 | 0.027 / 0.40 |
| COCO | B300 | 99.94% / 94.9% | 99.83% | 0.980 | 0.026 / 0.34 |
| DINOv3 ADE | B200 | 99.95% / 93.4% | 99.78% | 0.976 | 0.014 / 0.09 |
| DINOv3 ADE | B300 | 99.94% / 93.3% | 99.73% | 0.970 | 0.016 / 0.07 |

The pixels that change are where two class scores are close. bf16 was measured on DINOv3 (2.25 ms
on B200) with 3x the score error of fp16 and is not offered. The fp16 E2E cases check pixel
accuracy and mIoU against the Transformers model (see the thresholds files).

## FP8 quantization study (not shipped)

FP8 was measured on both checkpoints and is not shipped: it is up to 1.3x faster than the fp16
default, but the segmentation changes much more than with fp16 (some images lose most of their
confident pixels).

Recipe measured (code kept out of the tree): build-time weight quantization (per-tensor scale
`amax / 448`), static per-tensor activation scales from ModelOpt `FP8_DEFAULT_CFG` (max
calibration) on 200 ImageNet validation images, and `activation -> Quantize -> Dequantize (fp16)
-> MatMul` on the encoder linears (q, k, v, out and both MLP projections of all 24 layers);
everything else as in the fp16 build. On DINOv3 the layer-0 MLP projections are outliers (input
amax more than 20x the median of their kind) and stay unquantized.

TensorRT 11.5, batch 1. Quality on 200 other ImageNet validation images against the PyTorch fp32
model on B200 ("confident" = reference score >= 0.5; B300 gives the same within a few points), no
non-finite output in any FP8 build:

| Checkpoint, encoder linears in FP8 | B200 ms (vs fp16) | B300 ms (vs fp16) | Plan MiB | Confident pixels same class, mean / worst image | All pixels, worst image | Max score error per image, mean |
|---|---|---|---|---|---|---|
| COCO, none (fp16 default) | 3.51 | 3.93 | 613 | 99.93% / 92.0% | 93.9% | 0.03 |
| COCO, all six | 3.16 (1.11x) | 2.95 (1.33x) | 329 | 98.5% / 9.7% | 22% | 0.29 |
| COCO, all six, layers 0 to 17 | 3.27 (1.07x) | 3.21 (1.22x) | 400 | 98.1% / 10% | 21% | 0.27 |
| COCO, all six, layers 2 to 21 | 3.22 (1.09x) | 3.13 (1.26x) | 376 | 99.1% / 44% | 48% | 0.25 |
| COCO, q, k, v, out, fc1 | 3.32 (1.06x) | 3.09 (1.27x) | 423 | 99.0% / 45% | 52% | 0.26 |
| COCO, q, k, v, out | 3.39 (1.03x) | 3.81 (1.03x) | 517 | 99.2% / 45% | 50% | 0.23 |
| DINOv3 ADE, none (fp16 default) | 2.37 | 2.61 | 607 | 99.95% / 93.4% | 94.1% | 0.014 |
| DINOv3 ADE, all six (layer-0 MLP fp32) | 2.55 (0.93x) | 2.35 (1.11x) | 348 | 99.4% / 80% | 45% | 0.27 |

- Broken-scale check (COCO, all six, activation scales x0.1 / x0.3): confident pixels 6% / 76%,
  so the loss above is not a wiring error.
- The DINOv3 FP8 row was measured on a build that keeps the layer-0 MLP in fp32 instead of the
  shrunk fp16 projection; its speed is compared with the shipped fp16 build.

Ship rule: speed passes (>= 0.8x of the default on both GPUs), quality does not (the worst image
keeps 10% to 45% of its confident pixels on COCO and 80% on DINOv3, score error about 10x fp16).

## Not supported

- BF16 builds, quantization (FP8 was measured and is not shipped, see
  [FP8 quantization study](#fp8-quantization-study-not-shipped)), SwiGLU FFN variants, and batch
  sizes above 1.
- Sliding-window patch splitting (`do_split_image=true`) and stochastic inference masking
  (`0 < attn_mask_probs[i] < 1`).
- Panoptic and instance segmentation post-processing (requires a panoptic/instance Task API).

## Validate

```sh
cmake --build build --target trtmc trtmc_backend_trt trtmc_c trtmc_model_eomt test_eomt_task_contract
ctest --test-dir build --output-on-failure -R '^eomt_task_contract$'
TRTMC_NATIVE_BUILD_DIR=build python -m pytest families/eomt/tests -m "not gpu and not trt" \
  --ignore=families/eomt/tests/test_e2e.py -q
TRTMC_BINARY=build/trtmc TRTMC_RUNTIME_ROOT=build TRTMC_NATIVE_BUILD_DIR=build \
  python -m pytest families/eomt/tests/test_e2e.py --e2e-model eomt -q
```
