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

## Assets

Test media provenance and licenses are recorded in `ASSET_LICENSES.md`.
