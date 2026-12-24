# BLIP-2

The native image processor resizes the complete RGB image directly to the
checkpoint's square input. It preserves Pillow's bicubic coefficient and byte
rounding rules. Resize workspace uses one source row, four filtered rows,
axis coefficient tables and the fixed output; it does not allocate a
source-height by output-width intermediate image. This keeps tall, narrow
images from multiplying worker memory by the output width.

Applications accepting untrusted images should enforce source pixel and prompt
byte admission limits before calling the task. Input processing still takes
work proportional to the admitted input; the fixed inference profile and
generation limit do not replace application admission controls.

Reference preprocessing requires Pillow 13.x. Native resizing follows its
shape-dependent pass order, including vertical-first filtering for strongly
anisotropic downsampling, with byte rounding between passes. The native tests
include independent Pillow 13 pixel goldens and a tall-image allocation bound.

## Precision

The vision and decoder engines build in fp16 by default; `--precision fp32`
builds the previous fp32 engines (TF32 off). In fp16 the weights and the
activations between layers are fp16, the layer norms take their statistics in
fp32, the attention scores, mask and softmax stay fp32, and the engine inputs
and outputs (pixels, image features, logits) stay fp32.

One image and question, 16 generated tokens, 128-row sequence profile,
TensorRT 11.5 (engines driven like the native runtime, medians of 7 rounds):

| GPU | Request fp32 / fp16 | Decode step fp32 / fp16 | Vision fp32 / fp16 | Plans fp32 / fp16 |
|---|---|---|---|---|
| B200 | 301.8 / 36.8 ms (8.2x) | 17.62 / 2.06 ms | 18.47 / 2.47 ms | 13.9 / 7.0 GiB |
| B300 | 279.0 / 37.3 ms (7.5x) | 16.26 / 2.07 ms | 17.59 / 2.83 ms | 13.9 / 7.2 GiB |

Against the FP32 Transformers model on 64 held-out COCO validation images with
eight prompt styles (1160 teacher-forced positions over the prompt and the
greedy answer), the fp16 engines have a mean KL divergence of 0.00007 (B200)
and 0.00008 (B300) and 99.7% top-1 agreement, and give the same greedy answer (up to 24 tokens) for all 64
images. No non-finite logit occurred there or for noise, black and white images
decoded until the 128-row profile was full.

## Quantization

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  Salesforce/blip2-opt-2.7b \
  --revision 59a1ef6c1e5117b3f65523d1c6066825bcf315e3 \
  --precision fp16 --quantization fp8 --output blip2-opt-2.7b-fp8.bundle
```

No FP8 or NVFP4 checkpoint of BLIP-2 exists, so `--quantization fp8`
quantizes the original checkpoint while it builds the decoder engine
(`quantization.py`); FP8 weights are never stored. The default stays `none`.
The recipe starts from the VLM guideline of ModelOpt (language model only,
static per-tensor scales, max calibration) and drops the projections that
carry most of the loss:

| Part | Precision |
|---|---|
| attention output, `fc1` and `fc2` projections of the 32 OPT layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| q, k and v projections | fp16 (FP8 raised the KL about 8 times) |
| ViT, Q-Former, language projection, embeddings, tied head, norms, attention core | unchanged |

The input scales in `fp8_activation_scales.json` come from ModelOpt
`FP8_DEFAULT_CFG` over 256 COCO validation images with caption and question
prompts and 24 generated tokens each (`calibrate_scales.py`). The file is keyed
by the OPT config and the first values of the layer-0 `fc1` bias; other
checkpoints raise and point to the calibration tool. No input is more than 20
times the median of its kind. The Dequantize writes fp16 like the unquantized
GEMMs, so bias and ReLU stay in the GEMM epilogue.

TensorRT 11.5, same request as above, all variants of a GPU built and timed in
one job (medians of 7 interleaved rounds):

| GPU | Request fp16 / FP8 | Decode step fp16 / FP8 | Decoder plan fp16 / FP8 |
|---|---|---|---|
| B200 | 36.8 / 30.4 ms (1.21x) | 2.06 / 1.66 ms (1.24x) | 4.93 / 3.18 GiB |
| B300 | 37.3 / 29.2 ms (1.28x) | 2.07 / 1.56 ms (1.32x) | 5.17 / 3.18 GiB |

On the 64 held-out images above (1160 teacher-forced positions), against the
FP32 Transformers model, the FP8 engines have a mean KL divergence of 0.0034
(B200) and 0.0035 (B300) (fp16 engines: 0.00007 and 0.00008), 97.5% and 96.8%
top-1 agreement, a mean logit cosine of 0.9991 (lowest 0.987) and give the same
greedy answer for 56 and 52 of 64 images. No non-finite logit occurred there or
in the noise, black and white images decoded until the profile was full.

Recipes measured on B200 (same set, request speed against fp16): all six
projections KL 0.026 and 93% top-1 at about 1.3x; the shipped three 0.0034 at
1.21x; `fc1` and `fc2` only 0.0028 at 1.20x; all six with layers 0 and 31 in
fp16 0.025.

The FP8 E2E case (`manifests/blip2-opt-2.7b-fp8.json`) requires every native
token within 4.0 logit of the FP32 Transformers top logit when the model is
forced through the native tokens, and, on the teacher-forced reference answer,
a mean KL divergence below 0.015 and a lowest logit cosine above 0.98 (FP8:
KL 0.0033 to 0.0045, cosine 0.997 to 0.999; activation scales times 0.3 and
0.1 fail with KL 1.3 and 3.6).

### NVFP4 (not shipped)

NVFP4 was measured on top of this recipe (weights packed FP4 with an FP8 scale
per block of 16, activations quantized to FP4 at run time with the FP8 input
scale divided by 6; TensorRT 11.5, same set; B200 / B300):

| Layout | Request vs FP8 | KL (x FP8) | Top-1 |
|---|---|---|---|
| `fc1` and `fc2` NVFP4, attention output FP8 | 1.07x / 1.02x | 0.034 / 0.036 (10x) | 90.0% / 89.1% |
| `fc1` NVFP4, `fc2` and attention output FP8 | 1.03x / 0.97x | 0.032 / 0.033 (9.5x) | 90.3% / 89.6% |
| all three NVFP4 | 0.97x / 0.96x | 0.039 / 0.039 (11x) | 88.9% / 89.7% |

NVFP4 is at most 7% faster than FP8 and its loss is about 10 times the FP8
loss (the limit is 2 times), so it is not added. No non-finite logit occurred.
