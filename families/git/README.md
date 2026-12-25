# GIT image captioning

The GIT native WordPiece tokenizer uses ICU for Unicode normalization and
character handling. Install the ICU development package (for example,
`libicu-dev` on Ubuntu) before configuring a build that includes the GIT
family. The default all-family build includes GIT.

The TensorRT builder targets one image and one request at a time. FP16 is the
default precision; `--precision fp32` builds the original FP32 graph. In FP16
the projections, the attention matrix products, the word embedding table and
the LM head run in FP16, while the patch convolution, LayerNorm, the
activations, softmax, the residual adds, the key/value cache and the logits
stay FP32.

## FP8 quantization study (not shipped)

FP8 was measured on top of the FP16 default and is not used. Measured with
TensorRT 11.5 at batch 1 on B200 and B300; quality is teacher-forced against
Transformers FP32 on 64 held-out images (459 caption positions, greedy, 32 new
tokens).

| Build | Vision us B200 / B300 | Native request ms B200 / B300 | Bundle MiB | KL mean | Top-1 | Same caption as FP32 |
|---|---|---|---|---|---|---|
| fp32 | 2035 / 1947 | 190.5 / 263.0 | 749 | 6e-10 | 100% | 64/64 |
| fp16 (default) | 455 / 402 | 184.6 / 261.5 | 380 | 1.4e-5 / 3.6e-5 | 100% / 99.6% | 64 / 62 |
| FP8 vision tower | 409 / 382 | not faster | 299 | 2.1e-2 | 91.3% | 35/64 |
| FP8 text projections | - | - | 299 | NaN | - | 0/64 |
| FP8 everywhere, FP32 Dequantize | 486 / 490 | - | 220 | 2.2 | 38% | 0/64 |

FP8 recipe: per-tensor weight scale and static per-tensor input scale (max over
64 calibration images) on the vision and text projections, FP16 Dequantize; the
patch convolution, the embedding table and the LM head stay FP16.

Why not shipped:

- A native request is bound by the host: the decoder key/value cache is copied
  to and from the host every step, so a request takes 185 to 260 ms while the
  engines run about 12 ms. FP8 saves about 0.05 ms in the vision tower.
- Quality: FP8 in the vision tower alone changes 29 of 64 captions. FP8 on the
  text `output.dense` projection gives non-finite logits; FP8 on the text `key`
  projection drops top-1 to 70%. The other text projections alone are close
  (top-1 97% to 100%) but give no speed gain.
- FP32 Dequantize inside the FP16 graph gives wrong results on TensorRT 11.5.
