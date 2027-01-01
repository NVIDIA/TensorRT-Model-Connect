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
Batching and custom image sizes are rejected; `--quantization fp8` is described
below.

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

## FP8 quantization

`--quantization fp8` (with the fp16 default precision) quantizes the original
checkpoint while the engine is built; no FP8 checkpoint of AIMv2 exists. Every
scale is computed during the build and nothing derived from the weights is
stored:

- Weights: FP8 e4m3 with one scale per projection, `max(abs(weight)) / 448`.
- Activations: one static scale per projection input, `max(abs(input)) / 448`
  over 64 seeded synthetic images (smooth random color fields with a natural
  image spectrum, color blocks and edges, `quantization.calibration_images`)
  run through a float32 PyTorch copy of the vision transformer (about 2 s on a
  GPU). Calibration on 256 ImageNet validation images instead gives the same
  quality (mean relative L2 error 4.1% against 4.0%).

Quantized: the query, key and value projections (one shared Quantize), the
attention output projection, and the gate, up and down projections of every
block. A block whose down-projection input is more than 20 times the median of
all blocks keeps its feed-forward network in fp16 (blocks 0, 3, 9 and 23 of the
pinned checkpoint, whose massive activations reach about 3,200); the three
feed-forward projections are always quantized together. The patch
convolution, RMS normalizations, attention matmuls, attention pooling, visual
projection and L2 normalization stay fp16 or float32. The Dequantize layers
write fp16.

TensorRT 11.5, batch 1, CUDA graph, 224 × 224, against the fp16 default:

| GPU | fp16 | FP8 | Speedup |
|---|---|---|---|
| B200 | 1.00 to 1.03 ms | 0.96 ms | 1.05x to 1.07x |
| B300 | 0.95 ms | 0.88 ms | 1.08x |

The plan shrinks from 601 to 343 MiB. Against the float32 Transformers
reference on 1,000 ImageNet validation images (20 classes), FP8 embeddings have
mean cosine 0.9992 (smallest 0.997), mean relative L2 error 4.0% (fp16: 0.2%);
the nearest other image is the same for 89% to 91% of the images and
leave-one-out 20-NN top-1 is 97.3% to 97.5% (reference 97.4%); no non-finite
output. The FP8 E2E case gates cosine >= 0.998 and relative L2 <= 0.08
(measured 0.031 to 0.039); builds with the activation scales multiplied by 0.1
or 0.3 fail it.

Other recipes measured on the same images: the feed-forward network only (same
outlier rule) has 2.8% error but is 1.00x to 1.05x on B200 and 1.03x to 1.07x on
B300 (plan 438 MiB); quantizing the outlier blocks too gives 4.6% error. NVFP4
(FP4 weights, dynamic block-16 FP4 activations) of the same feed-forward
projections is slower than fp16 (1.04 ms on B200, 1.01 ms on B300) with 3.2x the
error of FP8 on the same projections, so it is not offered.
