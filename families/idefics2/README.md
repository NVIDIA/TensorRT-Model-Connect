# Idefics2

This family targets `HuggingFaceM4/idefics2-8b` at revision
`2c42686c57fe21cf0348c9ce1077d094b72e7698` using Transformers 5.3.0. Builds use
FP16 by default; `--precision fp32` and `--precision bf16` also build.
The native vision-language Task accepts one square RGB image with side 2..378,
inserts its image prefix, and generates greedy text within a 512-token capacity.
The published processor's four crops plus original image are preserved. Every
crop resizes to 378×378 with Pillow-compatible bilinear byte rounding and the
checkpoint's normalization. Other image geometries are explicitly rejected.

The family owns a SigLIP vision encoder, gated modality projection, three-layer
perceiver resampler, causal Mistral decoder, and native SentencePiece BPE.
Five vision calls produce the 320 image features. The text graph replaces image
placeholder embeddings and recomputes its causal prefix for each generated
token. The checkpoint's suppressed visual tokens and both EOS tokens are
preserved. TensorRT executes all neural network math; native orchestration
requires no Python, Torch, custom CUDA kernels, or sibling-family imports.

New bundles expose `images_text_to_text` v1.0 in C11 and C++17. Send one user
message containing an RGB image followed by the raw prompt. The Task accepts
contiguous HWC bytes in [0, 255] or FP32 values in [0, 1]. The family inserts
the image tokens and returns the generated suffix tokens and decoded text.
`max_new_tokens` defaults to 128 and shares the 512-token capacity with the
expanded prefix. The default stops at EOS 2 or 32002. Set `eos_token_id` to
either ID to stop on that ID alone. The original `vision_language_generation`
build selector and existing bundles remain usable through the native CLI.

Tests compare all small vision/perceiver boundaries and text logits against
unmodified upstream forwards at `5e-5` absolute and relative tolerance. The FP32
checkpoint case requires exact greedy token IDs and decoded text for a photo,
a checkerboard, a different prompt, repeat requests, rejection recovery, and
CLI execution. The FP16 case runs the same requests; the Transformers FP32
model, forced through the native tokens, must rank each of them within 0.5
logit of its top token, and the bundle plans must stay within a mean KL of
0.002 of the FP32 model on a 48-token teacher-forced passage. The FP8 case
uses bounds of 4.0 logit and a mean KL of 0.012. Its largest gap changes
from build to build (0.10 to 1.81 measured), so the KL bound is the main
check: FP8 builds measure 0.004 to 0.005, and builds with every activation
scale multiplied by 0.3 (KL 0.034 to 0.037) or 0.1 (KL 2.1) fail it.
Native preprocessing and tokenizer fixtures have separate oracles.

## Precision

In 16-bit builds the weights, projections, attention products and the
residual stream use the build type. The patch convolution, norm statistics,
the tanh GELU, RoPE, the attention scaling, mask and softmax, and the
vocabulary projection stay FP32; engine inputs and logits stay FP32, so the
native runtime and bundle layout are the same for every precision. Grouped
key/value heads broadcast over their query heads in 16-bit builds: TensorRT
11.5 fails to compile the repeated-head form at the 512-row text profile
(fused attention kernel out of shared memory).

TensorRT 11.5.0.63, batch one, one GPU. A request is five vision crops and
64 text calls (each call recomputes the 512-row prefix); medians of
interleaved rounds:

| GPU | Build | Text call | Vision crop | Request | Text plan | Vision plan |
|---|---|---|---|---|---|---|
| B200 | FP32 | 178.06 ms | 25.93 ms | 11525 ms | 27628 MiB | 4413 MiB |
| B200 | FP16 (default) | 7.97 ms | 2.38 ms | 522 ms (22.1x) | 14067 MiB | 2215 MiB |
| B200 | BF16 | 9.07 ms | 2.46 ms | 593 ms (19.4x) | 14067 MiB | 2215 MiB |
| B300 | FP32 | 142.07 ms | 22.87 ms | 9207 ms | 27628 MiB | 4413 MiB |
| B300 | FP16 (default) | 7.14 ms | 2.26 ms | 468 ms (19.7x) | 14066 MiB | 2215 MiB |
| B300 | BF16 | 7.46 ms | 2.32 ms | 489 ms (18.8x) | 14066 MiB | 2215 MiB |

Quality against Transformers FP32 (eager attention, TF32 off) on 27 requests:
24 COCO 2017 validation images cropped square and resized to 224 to 378
pixels, plus noise, black and white images, with three questions; every
position of the FP32 greedy answer (up to 32 tokens) and of a 48-token
teacher-forced passage (1628 positions). KL is KL(FP32 || engine) per
position; top-1 is the share of positions with the same argmax; gap is the
FP32 top logit minus the FP32 logit of the engine's argmax:

| GPU | Build | KL mean | Top-1 | Largest gap | Equal greedy answers |
|---|---|---|---|---|---|
| B200 | FP32 | 0 | 100% | 0 | 27/27 |
| B200 | FP16 | 0.00009 | 99.4% | 0.07 | 25/27 |
| B200 | BF16 | 0.00053 | 98.6% | 0.36 | 16/27 |
| B300 | FP32 | 0 | 100% | 0 | 27/27 |
| B300 | FP16 | 0.00017 | 98.5% | 0.14 | 20/27 |
| B300 | BF16 | 0.00068 | 98.3% | 0.36 | 15/27 |

FP16 is the default: as fast as or faster than BF16 with a 4 to 6 times
lower KL. No engine produced a non-finite logit.

## Quantization

`--quantization fp8` (with `--precision fp16` or `bf16`) quantizes the original
checkpoint while the text plan is built: W8A8 FP8 with per-tensor scales on
the q, k, v, o, gate, up and down projections of all 32 decoder layers (223
of 224; the layer 1 down projection stays FP16 because its calibrated input
range is an outlier). Weight scales come from the weights. The static
activation scales are in `fp8_activation_scales.json`, calibrated once with
ModelOpt FP8 max calibration by `calibrate_scales.py` on 256 COCO 2017 images
(not the evaluation images), each with a question and an answer-style text;
users do not run calibration. The vision encoder, connector, embeddings,
norms and the vocabulary projection keep the build precision. Same setup as
above, FP16 default against FP8:

| GPU | Build | Text call | Request | Text plan | KL mean | Top-1 | Largest gap | Equal greedy answers |
|---|---|---|---|---|---|---|---|---|
| B200 | FP16 | 7.97 ms | 522 ms | 14067 MiB | 0.00009 | 99.4% | 0.07 | 25/27 |
| B200 | FP8 | 5.33 ms | 353 ms (1.48x) | 7475 MiB | 0.0187 | 93.7% | 1.64 | 11/27 |
| B300 | FP16 | 7.14 ms | 468 ms | 14066 MiB | 0.00017 | 98.5% | 0.14 | 20/27 |
| B300 | FP8 | 5.07 ms | 336 ms (1.39x) | 7475 MiB | 0.0179 | 94.2% | 2.34 | 11/27 |

FP8 answers differ from the FP32 model more often than FP16 ones. Leaving the
down and o projections in FP16 lowers the KL to 0.011, but the text call is
then 1.30x faster than FP16 instead of 1.50x (B200: 6.13 against 5.33 ms).
No FP8 engine produced a non-finite logit.

`--quantization nvfp4` (W4A4 NVFP4, same projections) builds but is not
recommended: its KL is 0.153 (top-1 84%, largest gap 5.7 to 8.0, 5 to 8 of
27 greedy answers equal), eight times FP8, for a text call only 1.07 times
faster than FP8 (B300: 4.73 against 5.06 ms). NVFP4 on the MLP projections
only (4.68 ms) still has a KL of 0.11 to 0.12.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_idefics2`, `idefics2_e2e`,
`idefics2_tokenizer`, and `idefics2_preprocess`, then run
`pytest families/idefics2/tests --e2e-model idefics2 -q` with
`TRTMC_IDEFICS2_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY` set.
Mixed precision, sharding, chat templating, and dynamic KV caches are outside
this profile.
