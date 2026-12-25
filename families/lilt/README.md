# LiLT

LiLT RoBERTa EN Base returns one text feature vector per token for a document.
The `DocumentWordsToTokenFeatures` Task accepts caller-supplied words in
reading order and their XYXY pixel boxes. The original image dimensions define
the coordinate system. LiLT's text and layout streams use token IDs and
normalized boxes, and the encoder has no image-pixel input.

The family supports the Transformers `LiltModel` base architecture on TensorRT
in fp16 (default) or fp32, with one document per request and a fixed sequence
profile of up to 512 positions. An overlength request reports an error. Output rows include
special tokens and padding, identified by their token-to-word mapping.

The family tests compare token and box preprocessing with the Hugging Face
tokenizer and compare native features with Transformers at the pinned
checkpoint revision.

## Precision

The default build is fp16; `--precision fp32` builds the previous fp32 engine (TF32 off). In fp16
the projections, GELU, attention scores and softmax of both streams run in fp16; the embedding
sums, the residual streams, the LayerNorms and the `features` output stay float32, and the engine
inputs and outputs do not change.

TensorRT 11.5, one document, median of 9 rounds of 50 runs:

| GPU | Sequence profile | fp32 ms | fp16 ms | Speedup |
|---|---|---|---|---|
| B200 | 128 | 1.66 | 0.65 | 2.6x |
| B200 | 512 | 3.89 | 0.95 | 4.1x |
| B300 | 128 | 1.56 | 0.66 | 2.4x |
| B300 | 512 | 3.70 | 0.86 | 4.3x |

The plan shrinks from 497 to 252 MiB. Quality on the 50 FUNSD test forms (15108 word tokens, cut
into windows of the sequence profile), fp16 engine against the Transformers fp32 model (TF32 off),
B200 / B300, no non-finite output:

| Check | 128 positions | 512 positions |
|---|---|---|
| Token feature cosine, mean | 0.999995 to 0.999996 | 0.999994 to 0.999996 |
| Token feature cosine, worst token | 0.990 to 0.993 | 0.9987 to 0.9994 |
| Largest absolute feature error | 0.78 to 0.94 | 0.19 to 0.25 |
| Agreement of a FUNSD label probe on fp32 features | 99.67% to 99.72% | 99.78% to 99.81% |

The label probe is a logistic regression trained on fp32 features of the 149 FUNSD training forms;
it measures how often the fp16 features give the same label as the fp32 features. The fp16 E2E
cases check the two synthetic documents with a cosine floor of 0.9999 and an absolute error bound
of 0.15 (measured: cosine >= 0.99999, error <= 0.03 on B200 and B300).
