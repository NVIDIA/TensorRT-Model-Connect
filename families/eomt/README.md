# EoMT

This family builds EoMT and EoMT-DINOv3 checkpoints and serves them through the
`image_to_semantic_segmentation` Task (`IModel` and `IImageToSemanticSegmentation`).
The CLI command is `segment`.

## What runs where

- **Engine** (one TensorRT plan, float32, strongly typed, TF32 disabled, batch 1, static
  square input): patch projection, CLS and register tokens,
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

## Not supported

- FP16 / BF16 builds, quantization, SwiGLU FFN variants, and batch sizes above 1.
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
