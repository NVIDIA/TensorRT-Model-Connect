# Janus-Pro aligned image features

This family implements the understanding vision path of
`deepseek-community/Janus-Pro-1B` at revision
`1655280bb75959cc1cb85529a2a8b26e7016072e` as `image_to_spatial_features`
in FP32 on one GPU. It includes the complete 24-layer vision encoder, final
LayerNorm, and two-layer language-space aligner. No class token is inserted.

The native runtime accepts contiguous float32 RGB HWC images in `[0,1]`.
It applies Pillow bicubic resizing with the longest side at 384 pixels,
rounds resized dimensions to nearest with ties to even, enforces a minimum
side of 14, pads centrally with RGB 127, and normalizes with mean/std 0.5.
The result is one `image_features` map with shape `2048 x 24 x 24`, stride 16,
and the exact resize/padding transform from source image edges.

The E2E test compares three non-square images against the independent
Transformers 5.2 FP32 `JanusModel.get_image_features` result at
`atol=0.001`, `rtol=0.0001`, after converting its aligned patch rows to CHW.
A separate native preprocessing test covers both orientations, square input,
tie rounding, and the minimum-side rule against the Pillow processor.
Chat, language generation, VQ image generation, and other precisions are
outside this image-feature Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/janus/tests --e2e-model janus -q
```

Set `TRTMC_JANUS_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_janus.so`. Without a model directory, the
pinned checkpoint must be locally cached.

The resizer limits the source and each intermediate image to 32 Mi pixels.
Bundles record the decoded pixel limit and a 512 MiB decoder allocation budget
so the CLI can enforce those bounds while loading an encoded image.
