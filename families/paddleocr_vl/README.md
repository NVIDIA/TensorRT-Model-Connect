# PaddleOCR-VL

`families/paddleocr_vl` builds `PaddlePaddle/PaddleOCR-VL-1.6` (pinned revision
`132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd`) for `images_text_to_text`: one RGB
image and one question at a fixed image profile (default 560 × 280 pixels, 200
image tokens) and a fixed sequence profile (default 512 tokens). The bundle holds
two engines: the 27-layer vision encoder with its 2 × 2 merger, and the 18-layer
decoder with the output head. The decoder runs the whole sequence profile for
every generated token. The native runtime prepares the image, the prompt and the
multimodal positions and decodes greedily.

## Precision

`fp16` (default) and `fp32` are accepted. The FP16 build keeps the layer-norm and
RMS-norm statistics, the rotary angles and the attention mask in FP32; both
engines read and write FP32 tensors, so the runtime and the bundle format do not
depend on the precision. `--precision fp32` builds the previous network.

Measured with TensorRT 11.5 against Transformers 5.20.0 FP32 (eager attention) on
208 inputs at the default profile: 48 synthetic multi-line text pages and 160
OCRBench text-recognition crops placed on a white 560 × 280 page, question
`OCR:`, 2,870 teacher-forced output tokens:

| Build | Teacher-forced top-1 | Logit rel. L2 | Inputs with identical output | Mean CER vs FP32 | Answer found | Non-finite |
|---|---|---|---|---|---|---|
| Transformers FP32 | 100% | 0 | 208 / 208 | 0 | 91.3% | 0 |
| Transformers BF16 | 99.90% | 0.0176 | 204 / 208 | 0.0034 | 91.3% | 0 |
| `fp32` (B200, B300) | 100% | 0.000003 | 208 / 208 | 0 | 91.3% | 0 |
| `fp16` B200 | 99.97% | 0.0042 | 207 / 208 | 0.0010 | 91.8% | 0 |
| `fp16` B300 | 99.97% | 0.0058 | 207 / 208 | 0.0004 | 90.9% | 0 |

The largest activation of the FP32 model over these inputs and 192 calibration
inputs is 2,830 (decoder residual), far below the FP16 limit of 65,504.

Engine time for one page, all builds of a GPU in one job (vision encoder, then one
decoder call per generated token, CUDA events):

| GPU | Build | Vision | Decoder per token | Page, 27 / 43 tokens | Speedup |
|---|---|---|---|---|---|
| B200 | `fp32` | 20.2 ms | 8.02 ms | 237 / 365 ms | |
| B200 | `fp16` | 1.9 ms | 1.23 ms | 35 / 55 ms | 6.7x |
| B300 | `fp32` | 19.4 ms | 7.71 ms | 228 / 351 ms | |
| B300 | `fp16` | 1.8 ms | 1.19 ms | 34 / 53 ms | 6.6x |

The plans shrink from 3,459 to 1,736 MiB (vision 1,677 to 843, decoder 1,782 to
893). A native `trtmc run` of one page, including bundle loading, takes 3.3 to
1.9 s (B200) and 4.3 to 2.6 s (B300).

## FP8 quantization

`--quantization fp8` (with the `fp16` precision) quantizes the vision encoder while
the engine is built; the default stays `none`. No ModelOpt FP8 checkpoint of
PaddleOCR-VL exists, so the FP8 weights are computed from the original checkpoint
and never stored.

Recipe: W8A8 with per-tensor scales on the q, k, v, attention output, fc1 and fc2
projections of all 27 vision encoder layers (162 projections). Weight scale
`max(amax / 448, 2^-24)`; static input scale `max|input| / 448` (the ModelOpt max
statistic), calibrated once with `calibrate_fp8_scales.py` on 64 rendered text
pages and 128 OCRBench text crops (none of them in the evaluation set) and stored
in `fp8_activation_scales.json`. An input scale above 20 times the median of its
kind would keep that projection FP16 (none here). The patch embedding, position
table, norms, attention matmuls, the 2 × 2 merger and the whole decoder stay FP16.
The scale file is keyed by the vision encoder config and the first 8 values of
the vision post-layernorm weight, so another checkpoint is refused; a checkpoint
that already holds quantization scales is refused too.

Measured with TensorRT 11.5 on the 208 inputs of the precision section, against
Transformers 5.20.0 FP32:

| GPU | Build | Teacher-forced top-1 | Logit rel. L2 | Identical output | Mean CER vs FP32 | Answer found | Non-finite |
|---|---|---|---|---|---|---|---|
| B200 | `fp16` | 100% | 0.0043 | 208 / 208 | 0 | 91.3% | 0 |
| B200 | `fp16` + `fp8` | 99.90% | 0.0335 | 205 / 208 | 0.0015 | 91.8% | 0 |
| B300 | `fp16` | 100% | 0.0060 | 208 / 208 | 0 | 91.3% | 0 |
| B300 | `fp16` + `fp8` | 99.86% | 0.0337 | 204 / 208 | 0.0039 | 91.3% | 0 |

Transformers BF16 on the same inputs: 99.90% top-1, logit rel. L2 0.0176, 204 / 208.

| GPU | Build | Vision | Decoder per token | Page, 27 / 43 tokens | Speed vs `fp16` | Plans |
|---|---|---|---|---|---|---|
| B200 | `fp16` | 1.93 ms | 1.233 ms | 35.2 / 55.0 ms | | 1,736 MiB |
| B200 | `fp16` + `fp8` | 1.80 ms | 1.250 ms | 35.6 / 55.5 ms | 0.99x | 1,346 MiB |
| B300 | `fp16` | 1.83 ms | 1.221 ms | 34.8 / 54.3 ms | | 1,736 MiB |
| B300 | `fp16` + `fp8` | 1.68 ms | 1.193 ms | 33.9 / 52.9 ms | 1.03x | 1,346 MiB |

The vision engine is 1.07x to 1.09x faster and 46% smaller (843 to 453 MiB); the
page time is dominated by the decoder, so the page speed is unchanged. A native
`trtmc run` of one page, including bundle loading, takes 2.0-2.2 to 1.65-1.78 s
(B200) and 2.56-2.62 to 2.22-2.30 s (B300).

FP8 decoder projections (q, k, v, o, gate, up, down) were measured and are not
used: the decoder is not faster (0.99x to 1.04x per token) and the logit error
grows to 0.10 (top-1 99.65% to 99.69%, 198 to 199 of 208 identical outputs);
keeping the down or output projections, or the first and last layers, in FP16 did
not bring it below 0.09.

## Validation

The [FP32 manifest](tests/manifests/paddleocr-vl-1.6.json) renders two invoices
and requires exact generated token IDs and text against the isolated FP32
Transformers reference. The [FP16 manifest](tests/manifests/paddleocr-vl-1.6-fp16.json)
runs the same invoices against the same FP32 reference and bounds the character
error rate of the generated text (0.05). The [FP8 manifest](tests/manifests/paddleocr-vl-1.6-fp8.json)
checks the FP8 build the same way and also bounds the relative L2 error of the
vision engine's image features against Transformers FP32 (0.3; the FP8 build
gives 0.20 on both invoices). The invoices alone do not reveal mis-scaled FP8
activations: with every activation scale multiplied by 0.3 the text is still
exact, but the feature error is 0.49 (1.59 at 0.1), so the case fails. All
cases also require the invoice number in the text.
