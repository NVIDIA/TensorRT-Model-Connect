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

## Validation

The [FP32 manifest](tests/manifests/paddleocr-vl-1.6.json) renders two invoices
and requires exact generated token IDs and text against the isolated FP32
Transformers reference. The [FP16 manifest](tests/manifests/paddleocr-vl-1.6-fp16.json)
runs the same invoices against the same FP32 reference and bounds the character
error rate of the generated text (0.05); both cases also require the invoice
number in the text.
