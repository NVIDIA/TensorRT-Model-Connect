<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Video-LLaVA Family

Self-contained TensorRT-Model-Connect family for Hugging Face `video_llava`
(`VideoLlavaForConditionalGeneration`) checkpoints such as
[`LanguageBind/Video-LLaVA-7B-hf`](https://huggingface.co/LanguageBind/Video-LLaVA-7B-hf).

## Tasks and Architecture

- Tasks: `images_text_to_text` (default), `video_text_to_text`, `image_video_text_to_text`
- Precision: `bf16` (native BF16 weights; the vision towers and the multimodal projector run their projections as FP16 GEMMs with FP32 results and FP32 bias, and keep the patch embedding, layer norms, attention and QuickGELU/GELU in FP32, while the Llama decoder uses BF16 projections, BF16 RoPE tables, and BF16 `IAttention` inputs with overflow-safe FP32 RMSNorm, FP32 SwiGLU, FP32 residuals, and FP32 `lm_head` logits)
- Engines in one bundle:
  - `image_vision.plan`: CLIP ViT-L/14 `image_tower` through `vision_feature_layer=-2` (CLS dropped, 256 tokens/image) + `multi_modal_projector`
  - `video_vision.plan`: LanguageBind CLIP ViT-L/14 `video_tower` through `vision_feature_layer=-2` (CLS kept, 257 tokens/frame) + `multi_modal_projector`
  - `decoder.plan`: Llama-7B (Vicuna-7B v1.5) chunked prefill and KV-cached decode

## Build

```bash
trtmc build /path/to/Video-LLaVA-7B-hf \
  --output video-llava.bundle \
  --family video_llava \
  --task images_text_to_text \
  --precision bf16
```

## Vision Precision

The CLIP projections (q, k, v, out, fc1, fc2) and the two projector layers
are FP16 GEMMs whose results are cast to FP32 before the FP32 bias; a weight
outside the FP16 range raises. TensorRT 11.5, all engines of a GPU built and
timed in one job (medians of interleaved rounds); a request is one 8-frame
video, a 2072-row prompt in 128-row chunks and 64 decode steps:

| GPU | Vision GEMMs | 8-frame video | One image | Request | Vision plans |
|---|---|---|---|---|---|
| B200 | FP32 | 36.5 ms | 7.9 ms | 621 ms | 2 x 1.16 GiB |
| B200 | FP16 | 6.1 ms | 2.0 ms | 592 ms | 2 x 0.59 GiB |
| B300 | FP32 | 33.0 ms | 7.3 ms | 612 ms | 2 x 1.16 GiB |
| B300 | FP16 | 6.0 ms | 2.0 ms | 584 ms | 2 x 0.59 GiB |

Against the Transformers FP32 model on 16 eight-frame clips and 8 images
(COCO validation images, 32 teacher-forced tokens each), the mean KL goes
from 0.000023 to 0.000024 (B200) and 0.000043 (B300) for video, with 99.6%
to 100% top-1 agreement and no non-finite logit.

## Quantization

```bash
trtmc build /path/to/Video-LLaVA-7B-hf \
  --output video-llava-fp8.bundle \
  --family video_llava \
  --task images_text_to_text \
  --precision bf16 \
  --quantization fp8
```

No FP8 or NVFP4 checkpoint of this model exists, so `--quantization fp8`
quantizes the original checkpoint while it builds the decoder engine
(`quantization.py`); FP8 weights are never stored. The default stays `none`.
The recipe follows the dense-text and VLM guidelines of ModelOpt (language
model only, static per-tensor scales, max calibration):

| Part | Precision |
|---|---|
| q, k, v, gate, up and down projections of the 32 decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| `o_proj` | BF16: TensorRT 11.5 cannot build an FP8 Quantize on the `IAttention` output |
| `down_proj` of layers 1 and 30 (input scales 31 and 46 times the median of their kind) | BF16 |
| vision towers, projector, embedding, head, norms, attention core | unchanged |

The input scales in `fp8_activation_scales.json` come from ModelOpt
`FP8_DEFAULT_CFG` over 192 eight-frame pans and 64 single images from COCO
validation with questions and teacher-forced CNN/DailyMail answers, cut to
3072 tokens (`calibrate_scales.py`). The file is keyed by the decoder config
and the first values of the final norm weight; other checkpoints raise and
point to the calibration tool. The Dequantize writes BF16 like the
unquantized GEMMs; the fused gate/up kernel is turned off.

TensorRT 11.5, same timing and quality setup as in Vision Precision (KL and
top-1 against the Transformers FP32 model; video clips / images):

| GPU | Build | Prefill 128 rows | Decode step | Request | Decoder plan | Mean KL | Top-1 |
|---|---|---|---|---|---|---|---|
| B200 | BF16 | 6.71 ms | 7.70 ms | 606 ms | 12.6 GiB | 0.000024 / 0.000037 | 100% / 100% |
| B200 | FP8 | 5.58 ms | 6.87 ms | 534 ms | 7.1 GiB | 0.0013 / 0.0014 | 98.4% / 99.2% |
| B200 | NVFP4 (not shipped) | 5.36 ms | 6.39 ms | 500 ms | 4.0 GiB | 0.015 / 0.014 | 94.1% / 94.1% |
| B300 | BF16 | 6.48 ms | 7.43 ms | 584 ms | 12.6 GiB | 0.000043 / 0.000047 | 99.6% / 100% |
| B300 | FP8 | 5.35 ms | 6.64 ms | 515 ms | 7.1 GiB | 0.0014 / 0.0013 | 97.1% / 98.4% |
| B300 | NVFP4 (not shipped) | 5.44 ms | 6.35 ms | 499 ms | 4.0 GiB | 0.015 / 0.013 | 93.4% / 92.6% |

FP8 makes a request 1.13x faster than BF16 on both GPUs and
shrinks the decoder plan from 12.6 to 7.1 GiB, with no non-finite logit.
NVFP4 (all seven projections including `o_proj`, same outliers, W4A4 with
e4m3 block scales, global input scale `amax / 2688` from the same
calibration) is only 1.05x (B200, timed with FP8 in a separate job) and
1.03x (B300) faster than FP8 while its KL is 10 to 12 times the FP8 KL, so
it is not offered.

## Assets

Test media provenance and licenses are recorded in `ASSET_LICENSES.md`.
