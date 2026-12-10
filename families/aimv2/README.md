# AIMv2

Native FP32 image embeddings for `apple/aimv2-large-patch14-224-lit` at revision
`b17c109df4f9dbb941074073ad3771c28df5c826`.

The task is `image_to_embedding`. The family owns the full vision branch:
patch convolution, patch RMS normalization, learned positions, 24 transformer
blocks with RMS normalization and SwiGLU, learned-query attention pooling,
visual projection, and L2 normalization. It returns 768-dimensional embeddings
with `pooling=attention` and `normalization=l2`. This slice has no text encoder
or image/text scoring task. The embedding-space identifier is left unspecified.

The image path uses the Pillow mode of the Hugging Face CLIP processor: RGB,
bicubic shortest edge 224, center crop 224×224, 1/255 rescale, and the checkpoint
mean/std. The selected reference uses `CLIPImageProcessor` explicitly; this path
does not implement the torchvision fast-processor mode declared in the original
processor metadata. Only one image at the checkpoint resolution and FP32 are
supported. FP16, quantization, batching, and custom image sizes are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/aimv2/tests --e2e-model aimv2 -q
```

Set `TRTMC_AIMV2_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the pinned
checkpoint, native CLI, and DSO directory. The E2E compares every embedding
component with the independent projected and normalized Transformers image
branch for a nonsquare image and its mirror, and verifies unit vector length.

Preprocessing accepts up to 16 million pixels in the source image, resized
image, and intermediate horizontal resize buffer.
