# Kosmos-2.5 document vision features

This family builds the full document vision encoder of `microsoft/kosmos-2.5`
at revision `ec3c8051b697166514a31d646cfa36d6ef4c93d7` for
`image_to_spatial_features` in fp16 (default) or FP32, batch one, and one GPU.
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

## Precision

`--precision fp16` (default) runs the weights, projections, attention and
gated MLP in fp16; the RMS-normalization statistics and the engine input and
output stay FP32, so the runtime contract is unchanged. `--precision fp32`
builds the FP32 engine (TF32 off).

TensorRT 11.5, one 1024x1024 document; 18 held-out documents (6 CORD
receipts, 6 FUNSD forms, 6 invoices) with the `<ocr>` and `<md>` prompts.
The FP32 Transformers language model reads the engine features:
teacher-forced KL and top-1 along its FP32 greedy output (2,505 tokens),
and the free-running output (160 new tokens) against the FP32 output
(exact text, character error rate). GPU time, B200 / B300:

| Build | Encoder ms | Plan MiB | Feature cosine | KL | Top-1 | Same text | CER |
|---|---|---|---|---|---|---|---|
| FP32 | 155.3 / 129.8 | 1957 | 1.0 / 1.0 | ~0 / ~0 | 100% / 100% | 18 / 18 of 18 | 0 / 0 |
| fp16 (default) | 7.4 / 6.7 | 981 | 0.99994 / 0.99957 | 1.3e-5 / 1.0e-4 | 99.96% / 99.92% | 17 / 16 of 18 | 0.09% / 0.38% |

fp16 is 21x (B200) and 19x (B300) faster, with no non-finite value.

## FP8 quantization study (not shipped)

There is no official FP8 checkpoint. FP8 W8A8 (FP8 e4m3 weights with one
scale per tensor, `amax / 448`, and static per-tensor input scales
`max(abs(input)) / 448` over 48 calibration documents) was measured on top
of the fp16 build, same evaluation as above:

| Projections in FP8 | Encoder ms | Plan MiB | KL | Top-1 | Same text | CER |
|---|---|---|---|---|---|---|
| none (fp16 default) | 7.4 / 6.7 | 981 | 1.3e-5 / 1.0e-4 | 99.96% / 99.92% | 17 / 16 | 0.09% / 0.38% |
| all 126 (attention and MLP) | 6.5 / 5.6 | 508 | 3.1e-3 / 3.2e-3 | 99.2% / 99.0% | 6 / 4 | 11.4% / 11.4% |
| MLP `wi_0`, `wi_1`, `wo` | 6.9 / 6.0 | 670 | 2.2e-3 / 2.2e-3 | 99.0% / 99.2% | 3 / 6 | 11.7% / 2.8% |
| MLP `wi_0`, `wi_1` | 7.2 / 6.2 | 773 | 1.2e-3 / 1.1e-3 | 99.4% / 99.4% | 7 / 7 | 6.6% / 7.5% |

On B200, attention only, query / key / value only, per-row weight scales,
all projections but `wo`, and all but the four `wo` layers with outlier
inputs (layers 11, 14, 15 and 16; layer 16 has 18x the median `wo` input
range) gave the same picture (4 to 8 of 18 same text). No variant produced a
non-finite value. FP8 saves at most 12% to 16% of the encoder time over fp16
while the OCR text changes on most documents, so it is not offered.

## Validation

The direct test compares two images to the independent Transformers 5.2
`Kosmos2_5ForConditionalGeneration.vision_model` and complete published
processor defaults: the FP32 bundle at `atol=0.001`, `rtol=0.0001`, the fp16
bundle by the mean and smallest per-position cosine similarity and the
relative L2 distance of the features. CPU tests separately
compare standardization and patch coordinates, including a uniform image.
The builder reads only vision tensors from the indexed checkpoint shards.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/kosmos2_5/tests --e2e-model kosmos2_5 -q
```

Set `TRTMC_KOSMOS2_5_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
