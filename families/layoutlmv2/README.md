# LayoutLMv2

The `layoutlmv2` family runs
[microsoft/layoutlmv2-base-uncased](https://huggingface.co/microsoft/layoutlmv2-base-uncased)
through the `document_words_to_token_features` Task: a page image and its
words with boxes in, one feature row per text token out. The bundle holds one
engine with the ResNeXt-101 FPN visual backbone and the joint word, layout and
visual transformer, for a 128-token text profile (4 to 512 at build time) and
the 224-pixel visual profile.

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the float32
engine. In fp16 the visual backbone (convolutions with the frozen batch norm
folded), the embeddings, the transformer and its relative position biases run
in fp16; the pixel normalization and the layer-norm statistics stay float32
and the features are returned as float32. Engine time at the 128-token
profile, TensorRT 11.4:

| GPU | fp32 | fp16 (default) |
|---|---|---|
| B200 | 5.23 ms | 1.12 ms |
| B300 | 5.03 ms | 1.12 ms |

The plan is 382 MiB instead of 761 MiB. On the 50 FUNSD test forms the fp16
features have token cosine at least 0.9997 (mean 0.999997) and a largest
absolute error of 0.010 against the float32 Transformers model; no output is
non-finite on black, white and noise pages. The fp16 E2E case bounds the
error at 0.05 and the cosine at 0.999.

## FP8 quantization study (not shipped)

An FP8 (W8A8) engine was built from the original checkpoint with the recipe
of the small-encoder guideline (ModelOpt and Edge-LLM public recipes): the
fused query/key/value, attention output, intermediate and output dense of
the 12 transformer layers in FP8 e4m3; weights quantized at build time with
one scale per output row (`amax / 448`); static per-tensor input scales
calibrated with forward pre-hooks (`max(abs(input)) / 448`, the ModelOpt max
statistic) on the float32 Transformers model over the 149 FUNSD train forms
(`nielsr/funsd` revision `7e7eeeed`). The visual backbone, embeddings, norms,
relative position biases and attention stayed fp16. Measured on the first 50
FUNSD test forms against the float32 Transformers model, TensorRT 11.4:

| | B200 | B300 |
|---|---|---|
| Engine time, fp16 / FP8 | 1.11 / 1.11 ms | 1.12 / 1.03 ms |
| Plan, fp16 / FP8 | 382 / 302 MiB | 383 / 302 MiB |
| Token cosine mean, 1st percentile | 0.9965, 0.991 | 0.9964, 0.992 |
| Lowest token cosine | 0.336 to 0.982 (depends on the build) | 0.336 |

In 2 of 6 builds of the same network one text token (a `.` near the end of
one form) had cosine 0.34 and an absolute error of 0.8 against the
reference; fp16 builds never go below 0.9997. Builds that keep the
intermediate dense or the fused query/key/value in fp16 showed the same
token error. FP8 is not shipped: the speed gain is small (1.00x on B200,
1.09x on B300) and a build can return a wrong feature row.
