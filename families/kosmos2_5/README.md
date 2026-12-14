# Kosmos-2.5 document vision features

This family builds the full document vision encoder of `microsoft/kosmos-2.5`
at revision `ec3c8051b697166514a31d646cfa36d6ef4c93d7` for
`image_to_spatial_features`, FP32, batch one, and one GPU.
It implements per-image standardization, 16-pixel RGB patch packing,
patch projections, learned row/column embeddings, all 18 bidirectional
attention and gated tanh-GELU blocks, and final RMS normalization.
The output is a `document_features` map of shape `1536 x 64 x 64`, stride 16.
The latent-query image-to-text resampler and language model are outside
this spatial vision feature slice.

The native Task accepts only 1024x1024 float32 RGB HWC images in `[0,1]`.
It quantizes pixels to uint8, standardizes over the complete image, and
uses the official standard-deviation floor for uniform images. At this
source size the default 4096-patch processor preserves dimensions and
needs no patch padding. Rows and columns are numbered from one.
The source-to-processed transform is identity. Other source sizes are rejected.

The direct test compares two images to the independent Transformers 5.2
`Kosmos2_5ForConditionalGeneration.vision_model` and complete published
processor defaults at `atol=0.001`, `rtol=0.0001`. CPU tests separately
compare standardization and patch coordinates, including a uniform image.
The builder reads only vision tensors from the indexed checkpoint shards.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/kosmos2_5/tests --e2e-model kosmos2_5 -q
```

Set `TRTMC_KOSMOS2_5_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
