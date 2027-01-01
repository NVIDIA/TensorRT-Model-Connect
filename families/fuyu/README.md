# Fuyu

The Fuyu family runs the original [Fuyu-8B](https://huggingface.co/adept/fuyu-8b)
checkpoint in BF16 with TensorRT through the `images_text_to_text` Task.
The decoder conditions on raster-ordered RGB patches and one user prompt.
It inserts one image newline per patch row and greedily generates until
the checkpoint EOS or the requested token limit.

The native Task accepts one contiguous RGB image and one text part in a single
user message. The processor preserves aspect ratio, resizes to fit 1920 × 1080
and pads partial 30 × 30 patches. The build defaults to a 4096-token context
and supports an explicit limit up to the checkpoint context. The sequence budget
includes the image, prompt and generated tokens. Tool calls and grounding
coordinate prompts are outside this implementation.

```bash
trtmc build /path/to/fuyu-8b --task images_text_to_text --precision bf16 --output fuyu.bundle
trtmc run fuyu.bundle --image example.png --prompt $'What is shown in the image?\n' --max-new-tokens 16
```

The patch projection and the decoder projections run as BF16 GEMMs. The norms, RoPE,
attention scores and probabilities, the squared ReLU, the residual sum and the output
head run in FP32; the FP32 head keeps near-tied logits in order for the greedy argmax.

## Quantization

`quantization="fp8"` (BF16 precision; the default stays `none`) quantizes the original
BF16 checkpoint while the engine is built (`quantization.py`). FP8 weights and all scales
are computed during the build and never stored. No FP8 or NVFP4 checkpoint of this model
is published.

| Part | Precision |
|---|---|
| fused query/key/value, attention output and both MLP projections of the 36 decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale `max(abs(x)) / 448`, FP32 Dequantize, bias added after the GEMM |
| patch projection, embedding, layer norms, QK norms, attention, squared ReLU, output head | unchanged |

The input scales are calibrated during the build. The builder first compiles a BF16
engine with a 1024-token context and one extra output per quantized input (its largest
absolute value), runs it on 24 synthetic pictures (color gradients, noise, shapes and
printed words, 8 x 12 to 24 x 32 patches) with four questions and 16 greedy tokens each,
then builds the FP8 engine. The FP8 build takes about twice as long as the BF16 build
(B200: about 100 -> 200 s). Scales taken from 160 real photos and documents gave the same
quality (mean KL 0.0084 against 0.0088 below).

TensorRT 11.5, 4096-token context, through `trtmc run` (median of 5 runs):

| GPU | Decode BF16 / FP8 | Engine |
|---|---|---|
| B200 | 55.6 / 61.9 tokens/s (1.11x) | 19.5 / 12.8 GiB |
| B300 | 55.2 / 61.4 tokens/s (1.11x) | 19.5 / 12.8 GiB |

A 1015-token document prompt takes 219 / 202 ms (B200) and 211 / 196 ms (B300) for the
BF16 / FP8 engine, measured with the engine driven from Python like the runtime.

Against Transformers FP32 on 32 image prompts (24 photos with a caption or a question,
8 documents with a reading question; 526 teacher-forced positions), the FP8 engine has a
mean KL divergence of 0.0086 to 0.0088 and 97.3% to 97.7% top-1 agreement (BF16 engine:
0.0007 and 99.6%), and 20 to 24 of 32 greedy answers stay identical (BF16: 30). The scales
are calibrated on the build GPU, so they differ slightly between B200 and B300. A document
prompt and a photo prompt decoded for 1500 tokens give no non-finite logit on B200 and
B300.

The FP8 E2E cases (`tests/manifests/fuyu-8b-fp8.json`) require the expected answer, every
native token within 4.0 logits of the FP32 Transformers top logit, and a mean
teacher-forced KL divergence of at most 0.05 along a 24-token Transformers caption of the
test image (measured 0.005 to 0.007; input scales x0.3 give 0.16 to 0.18 and x0.1 give
3.0 to 3.2).

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) for the two
MLP projections, with FP8 elsewhere, was measured on B300 and is not offered: the engine
is 10.8 GiB but decode is 1.01x of FP8 and the KL divergence is 0.036 (4.8 times FP8).

The linked checkpoint is distributed under CC-BY-NC-4.0. The bundle is built
locally from the upstream files. The premerge cases compare native greedy token
IDs and text to Transformers and capture the same PNG supplied to both.
