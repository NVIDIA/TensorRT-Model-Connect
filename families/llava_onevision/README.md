# LLaVA-OneVision Qwen2 0.5B

This family builds [llava-hf/llava-onevision-qwen2-0.5b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf)
for the `images_text_to_text` and `video_text_to_text` Tasks on the TensorRT backend.
A bundle built for either primary Task exposes both SDK entry points.

The bundle stores a SigLIP vision tower with the multimodal projector and a Qwen2
decoder with tied input and output embeddings. The FP16 graph widens reductions,
attention probabilities, gated MLP arithmetic and logits to FP32. The decoder
consumes image embeddings in bounded prefill chunks and generates with a compact
FP16 KV cache.

The SigLIP, projector and decoder projections run as FP16 GEMMs with FP32
accumulation, like the Transformers FP16 model; a bias is added in FP32, and the
tied vocabulary projection (the logits) stays an FP32 GEMM. Compared with FP32
GEMMs for every projection (TF32 off), a request (one COCO image, "Describe this
image in one sentence.", about 27 generated tokens, TensorRT 11.4) is 1.30x
faster on B200 (379 -> 291 ms) and 1.35x faster on B300 (360 -> 267 ms), a
decode step takes 5.8 ms instead of 7.5 ms (B200) and 5.4 ms instead of 7.3 ms
(B300), and the bundle shrinks from 3682 to 2242 MiB. On 40 held-out COCO
images the Transformers FP32 model, forced through the generated tokens, agrees
with 99.7% (B200) and 99.8% (B300) of them, and 200 yes/no object questions give
99.0% accuracy, the same as the Transformers FP32 model. A full 128-row chunk
over a full 4096-row cache with inputs up to 128x the embedding scale gives no
non-finite value.

Image requests accept one or more HWC RGB, RGBA or grayscale images. The family
uses AnyRes tiling for a single image and square-padded base views for multiple
images, matching the checkpoint's processor. Video requests accept one video as
ordered frames. All supplied frames are pooled and used. Input media and generated
tokens must fit the configured context window. The family accepts uint8 or finite
float32 pixels in the SDK's documented range.

The input used by the image case is attributed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
The video case creates its input frames in the test directory.

## Quantization

`--quantization fp8` quantizes the original checkpoint while the decoder engine
is built; FP8 weights are never stored. The query, key, value, output, gate, up
and down projections of all 24 Qwen2 decoder layers get per-tensor FP8 weights
(amax / 448, floor 2^-24) and static activation scales from
`fp8_activation_scales.json`, calibrated with ModelOpt `FP8_DEFAULT_CFG` (max)
on the first 64 COCO val2017 images (by image id) with four prompts and four
text-only requests answered by greedy `generate` (`calibrate_fp8_scales.py`).
The down projections of layers 2 and 22 are outliers (input scale above 20x the
median of their kind) and stay FP16. The SigLIP tower, the projector, the
embedding, the norms, the attention products and the logits are not quantized.
The default stays unquantized; a checkpoint that is already quantized, or a
model config without a scale table, is refused.

TensorRT 11.4, the request above on the next 40 COCO val2017 images, against
the FP16 default:

| Build | Request B200 | Request B300 | Decode step B200 / B300 | Bundle |
|---|---|---|---|---|
| FP16 (default) | 291.0 ms | 266.5 ms | 5.78 / 5.38 ms | 2242 MiB |
| FP16 + FP8 | 285.6 ms (1.02x) | 268.1 ms (0.99x) | 5.44 / 5.26 ms | 1912 MiB (-15%) |

| Build (B200 / B300) | Forced tokens equal to the FP32 model's top token | Caption equal to the FP32 model | Yes/no object questions (200, next 100 images) |
|---|---|---|---|
| Transformers FP32 | - | - | 99.0% |
| FP16 (default) | 99.7% / 99.8% | 95% / 95% | 99.0% / 99.0% |
| FP16 + FP8 | 95.3% / 95.3% | 30% / 32.5% | 99.5% / 99.0% |

FP8 changes the wording of most captions after the first near tie but not the
task answers. The non-finite stress above gives finite logits for the FP8 build
as well. The FP8 E2E cases require the expected answer, and the FP32 model,
forced through the native tokens of the answer and of a one-sentence
description, must rank every native token within a logit gap of 3.0 of its top
token and agree with at least 80% of them (the FP8 build: gap 0.0, 100%).
