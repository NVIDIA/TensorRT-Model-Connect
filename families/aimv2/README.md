# AIMv2

Native image embeddings for `apple/aimv2-large-patch14-224-lit` at revision
`b17c109df4f9dbb941074073ad3771c28df5c826`, fp16 by default (see Precision).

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
processor metadata. Only one image at the checkpoint resolution is supported.
Quantization, batching, and custom image sizes are rejected.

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

## Precision

`--precision fp16` (the default) runs the projections, the SwiGLU, the attention
and the attention pooling in float16. The residual stream, the RMS normalization
statistics, the patch convolution, the learned positions and the final L2
normalization stay float32, and the engine input and output are float32 at every
precision, so the runtime is unchanged. `--precision fp32` keeps the float32
engine (TF32 off). Both use builder optimization level 3.

The residual stream of the checkpoint reaches about 2,900 on real images (the
reason it stays float32); the largest projection output is about 1,600, far
below the float16 range.

TensorRT 11.5, batch 1, CUDA graph, 224 × 224:

| GPU | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 5.75 ms | 1.03 ms | 5.6x |
| B300 | 5.56 ms | 0.95 ms | 5.9x |

The plan shrinks from 1196 to 601 MiB. Against the float32 Transformers
reference on 1,000 ImageNet validation images (20 classes), the fp16 embeddings
have mean cosine 0.999997 (smallest 0.99996) and mean relative L2 error 0.2% to
0.3%; the nearest other image is the same for 99.6% to 99.8% of the images and
leave-one-out 20-NN top-1 stays 97.4%; no non-finite output. The fp16 E2E case
gates cosine >= 0.9999 and relative L2 <= 0.01 (measured 0.0012 to 0.0032); the
fp32 case keeps its tighter gate.
