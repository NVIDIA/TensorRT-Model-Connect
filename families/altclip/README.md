# AltCLIP

Native image embeddings for `BAAI/AltCLIP` at revision
`17788d7d45af0e41d0f10682fe91d655ac96435c`.

The task is `image_to_embedding`. This family owns the image branch: patch
convolution, class and learned position embeddings, pre-layer normalization,
24 transformer blocks with QuickGELU, class-row post-layer normalization,
visual projection, and L2 normalization. It returns 768-dimensional embeddings
with `pooling=cls` and `normalization=l2`. The embedding-space identifier is
left unspecified. Text encoding and image/text scoring are outside this slice.

Preprocessing matches the checkpoint's Pillow CLIP processor: RGB, bicubic
shortest edge 224, center crop 224×224, 1/255 rescale, and the checkpoint mean/std.
The engine builds in fp16 by default; `--precision fp32` builds the float32 engine.
Only one image and the native resolution are supported. Quantization, batching, custom
image sizes, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/altclip/tests --e2e-model altclip -q
```

Set `TRTMC_ALTCLIP_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The E2E compares every
embedding component with the projected and normalized Transformers vision
branch for a nonsquare image and its mirror, and checks unit vector length.
The fp32 case allows 1e-4 per component; the fp16 case allows 5e-3 and needs a
cosine of at least 0.9995.

Preprocessing accepts up to 16 million pixels in the source image, resized
image, and intermediate horizontal resize buffer.

New bundles declare their 16,000,000-pixel input budget in the optional `image_input_limits.json` section. The native CLI checks image headers before decoding when that section is present. It caps cumulative decoder allocations at 512 MiB. Use a seekable image file for this check. Rebuild an existing bundle to enable the CLI check.

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the previous float32
engine (TF32 off). In fp16 the 24 encoder layers run in float16 and the layer norms take
their statistics in float32; the patch convolution, the class and position embeddings, the
pre-layer norm, the class-row post-layer norm, the visual projection, the L2 normalization
and the engine I/O stay float32. Batch 1, TensorRT 11.5, one 224x224 image:

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | plan MiB fp32 / fp16 |
|---|---|---|---|---|
| B200 | 6.187 | 0.958 | 6.5x | 1160.9 / 585.4 |
| B300 | 5.904 | 0.927 | 6.4x | 1160.9 / 585.4 |

ImageNet zero-shot on 1000 held-out validation images (one per class, the AltCLIP text
tower with the prompt `a photo of a <class>.`): top-1 73.0% for the fp16 engine, the same
as PyTorch fp32 and the fp32 engine; the same class for 99.7% to 100% of the images;
embedding cosine to PyTorch fp32 0.99998 on average (lowest 0.9998). No non-finite output
on noise, black and white images.
