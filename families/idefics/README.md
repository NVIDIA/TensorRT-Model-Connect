# IDEFICS

This family supports HuggingFaceM4/idefics-80b-instruct for the
`images_text_to_text` task with a single TensorRT GPU and BF16 checkpoint
weights. The native pipeline accepts a user message with one RGB image and one
text question. It generates greedily, stopping at EOS or the end of utterance.

The vision plan runs CLIP and the Perceiver once per request. Decoder stages
apply gated vision cross-attention every fourth language layer. They share the
image features and reevaluate the causal prefix for each generated token.
The input token embedding tables are gathered on the host. The bundle carries
the tokenizer, weights and plans required for offline inference.

The family tests compare generation and input preprocessing with Transformers.
See the repository's `ASSET_LICENSES.md` for the test images.

## Quantization

`--quantization mxfp8` quantizes the original BF16 checkpoint while the
decoder plans are built: W8A8 MXFP8 (FP8 E4M3 values with one power-of-two
E8M0 scale per 32 inputs) on the q, k, v, o, gate, up and down projections of
all 80 decoder layers and of the 20 gated cross-attention layers. Weight block
scales come from the weights; activations are quantized by TensorRT on every
call, so there is no calibration step and no stored scale file. The CLIP
tower, the Perceiver, the embeddings, the norms and both vocabulary
projections stay BF16. The default stays `--quantization none`.

Measured with TensorRT 11.5 (sequence profile 128, builder optimization level
1 as in the default build): a request is one image, a 20-token question and
16 generated tokens; KL and top-1 compare the next-token distribution with
the BF16 plans over 24 image questions and 16 teacher-forced steps (336
steps).

| GPU | Build | Request | Decoder pass | Plans | KL mean | Top-1 |
|---|---|---|---|---|---|---|
| B200 | BF16 | 538 ms | 33.1 ms | 148.5 GiB | - | - |
| B200 | MXFP8 | 438 ms (1.23x) | 27.0 ms | 77.5 GiB | 0.0022 | 97.6% |
| B300 | BF16 | 471 ms | 29.0 ms | 148.5 GiB | - | - |
| B300 | MXFP8 | 416 ms (1.13x) | 25.6 ms | 77.5 GiB | 0.0022 | 97.3% |

Two BF16 builds with different kernels differ by a KL of 0.00035. No MXFP8
plan produced a non-finite logit. Every projection runs as a block-scaled
E4M3 GEMM; the attention stays FP32 as in the BF16 build. Builder
optimization level 3 does not change the speed of either build (B200: BF16
547 ms, MXFP8 438 ms).

The plans add `2**-100` to the activation before the dynamic quantization:
TensorRT 11.5 returns NaN for an all-zero 32-input block when the input shape
is static (the image features feeding the cross-attention k and v). The
offset leaves every BF16 activation above `2**-91` unchanged.

NVFP4 was studied and is not offered. With the q, k, v, o, gate and up
projections in W4A4 NVFP4 (run-time block scales, a constant global
activation scale, since TensorRT 11.5 needs a build-time constant there) and
the down projection in MXFP8, the plans are 51.1 GiB and a B300 request takes
292 ms (1.43x faster than MXFP8), but the KL is 0.0109 (top-1 97.6%), about
five times MXFP8; a global scale of 1/16 instead of 1 gives 0.0100. On B200
the TensorRT 11.5 builder aborts on these NVFP4 decoder plans.
