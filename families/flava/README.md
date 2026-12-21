# FLAVA

Install this family's build dependencies with
`python -m pip install -r families/flava/requirements.txt`.

Native FP32 unmasked image embeddings for `facebook/flava-full` at revision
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
before cropping. Only FP32, one image, and the native resolution are supported.
FP16, quantization, batching, custom image sizes, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/flava/tests --e2e-model flava -q
```

Set `TRTMC_FLAVA_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the pinned
checkpoint, native CLI, and DSO directory. The E2E compares every image embedding
component with the projected, normalized class row from the independent
Transformers image branch for a nonsquare image and its mirror, and checks
unit vector length.
