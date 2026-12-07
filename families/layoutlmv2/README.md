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
