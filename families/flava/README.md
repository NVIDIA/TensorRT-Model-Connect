# FLAVA

Install this family's build dependencies with
`python -m pip install -r families/flava/requirements.txt`.

Native unmasked image embeddings for `facebook/flava-full` at revision
`51e2b5fac49169959b01da7f3708d8e0d8d7304a`.

The task is `image_to_embedding`. The family owns the image branch: biased patch
convolution, class and learned position embeddings, 12 pre-normalized transformer
blocks with exact erf GELU, final layer normalization, class-row image projection,
and L2 normalization. It returns the 768-dimensional image representation used by
the pretrained global contrastive path, with `pooling=cls` and `normalization=l2`.
The embedding-space identifier is left unspecified. Text, multimodal fusion,
masked-image codebook predictions, and pretraining losses are outside this slice.

Preprocessing matches the checkpoint's FLAVA processor: bicubic resize of the
whole RGB image to 224×224, 1/255 rescale, and the checkpoint mean/std. The declared
224×224 center crop is a no-op after that resize. It does not preserve aspect ratio
before cropping. One image at the native resolution is supported, in fp16 (the
default) or fp32, optionally with FP8 projections (see below). Other quantization
formats, batching, custom image sizes, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/flava/tests --e2e-model flava -q
```

Set `TRTMC_FLAVA_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the pinned
checkpoint, native CLI, and DSO directory. The E2E compares every image embedding
component with the projected, normalized class row from the independent
Transformers image branch for a nonsquare image and its mirror, and checks
unit vector length. The fp32 case bounds every component (1e-4); the fp16 case
bounds the cosine (at least 0.9999) and the largest component error (0.003), and
the FP8 case the same two values at 0.99 and 0.03.

## Precision

The default build is fp16: the 12 encoder blocks (projections, attention, GELU,
residual stream) run in float16. The patch convolution, the class and position
embeddings, the layer-norm statistics, the final layer norm, the image projection
and the L2 normalization stay float32, and the engine still reads float32 pixels
and writes a float32 embedding. `--precision fp32` builds the float32 engine
(TF32 off).

TensorRT 11.5, one image, CUDA-graph replay of the engine:

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp32 | 1.894 ms | 1.891 ms | 330 MiB |
| fp16 (default) | 0.384 ms (4.93x) | 0.482 ms (3.92x) | 169 MiB |

On 1000 held-out ImageNet validation images the fp16 embeddings have a cosine of
at least 0.99997 to the Transformers fp32 embeddings (largest component error at
most 0.0016) and give the same zero-shot class (1000 `a photo of a <class>.`
prompts embedded by the Transformers text branch) on 996 and 999 of 1000 images
(B200, B300); zero-shot accuracy 58.6% and 58.3% against 58.3%. No non-finite
output, also for all-zero, saturated and noise inputs. The largest residual-stream
value of the reference on these images is 16.5.

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes the original
checkpoint at build time. Query, key, value, the attention output,
`intermediate.dense` and `output.dense` of all 12 encoder blocks (72 projections)
get per-tensor FP8 weights (amax / 448) and static activation scales from
`fp8_activation_scales.json`. The scales were calibrated once with
`calibrate_fp8_scales.py` (largest input of each projection over 500 ImageNet
validation images, divided by 448); FP8 weights are never stored. Dequantize and the
GEMMs run in fp16; the patch convolution, embeddings, layer norms, attention
matmuls, final layer norm, image projection and L2 normalization are not quantized.
FP8 with `--precision fp32` raises, and so does a checkpoint without calibrated
scales.

TensorRT 11.5, one image, CUDA-graph replay of the engine:

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp16 (default) | 0.384 ms | 0.482 ms | 169 MiB |
| fp16 + FP8 | 0.368 ms (1.04x) | 0.365 ms (1.32x) | 88 MiB |

On 1000 held-out ImageNet validation images (not used for calibration) the FP8
embeddings have a mean cosine of 0.997 to the Transformers fp32 embeddings (lowest
0.913) and give the same zero-shot class as the fp32 model on 952 to 954 of 1000
images; zero-shot accuracy 58.2% to 58.4% against 58.3%. No non-finite output.
Leaving the attention output projection in fp16 was not better (953 of 1000,
0.381 and 0.388 ms, 95 MiB).
