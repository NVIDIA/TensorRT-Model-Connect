# AltCLIP

Native FP32 image embeddings for `BAAI/AltCLIP` at revision
`17788d7d45af0e41d0f10682fe91d655ac96435c`.

The task is `image_to_embedding`. This family owns the image branch: patch
convolution, class and learned position embeddings, pre-layer normalization,
24 transformer blocks with QuickGELU, class-row post-layer normalization,
visual projection, and L2 normalization. It returns 768-dimensional embeddings
with `pooling=cls` and `normalization=l2`. The embedding-space identifier is
left unspecified. Text encoding and image/text scoring are outside this slice.

Preprocessing matches the checkpoint's Pillow CLIP processor: RGB, bicubic
shortest edge 224, center crop 224×224, 1/255 rescale, and the checkpoint mean/std.
Only FP32, one image, and the native resolution are supported. FP16, quantization,
batching, custom image sizes, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/altclip/tests --e2e-model altclip -q
```

Set `TRTMC_ALTCLIP_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The E2E compares every
embedding component with the projected and normalized Transformers vision
branch for a nonsquare image and its mirror, and checks unit vector length.

Preprocessing accepts up to 16 million pixels in the source image, resized
image, and intermediate horizontal resize buffer.

New bundles declare their 16,000,000-pixel input budget in the optional `image_input_limits.json` section. The native CLI checks image headers before decoding when that section is present. It caps cumulative decoder allocations at 512 MiB. Use a seekable image file for this check. Rebuild an existing bundle to enable the CLI check.
