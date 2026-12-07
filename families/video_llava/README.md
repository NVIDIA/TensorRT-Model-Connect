<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Video-LLaVA Family

Self-contained TensorRT-Model-Connect family for Hugging Face `video_llava`
(`VideoLlavaForConditionalGeneration`) checkpoints such as
[`LanguageBind/Video-LLaVA-7B-hf`](https://huggingface.co/LanguageBind/Video-LLaVA-7B-hf).

## Tasks and Architecture

- Tasks: `images_text_to_text` (default), `video_text_to_text`, `image_video_text_to_text`
- Precision: `bf16` (native BF16 weights with FP32 norms, RoPE, attention, activations, and logits)
- Engines in one bundle:
  - `image_vision.plan`: CLIP ViT-L/14 `image_tower` through `vision_feature_layer=-2` (CLS dropped, 256 tokens/image) + `multi_modal_projector`
  - `video_vision.plan`: LanguageBind CLIP ViT-L/14 `video_tower` through `vision_feature_layer=-2` (CLS kept, 257 tokens/frame) + `multi_modal_projector`
  - `decoder.plan`: Llama-7B (Vicuna-7B v1.5) chunked prefill and KV-cached decode

## Build

```bash
python3 -m tensorrt_model_connect.build \
  --model-dir /path/to/Video-LLaVA-7B-hf \
  --output video-llava.bundle \
  --family video_llava \
  --task images_text_to_text \
  --precision bf16
```

## Assets

Test media provenance and licenses are recorded in `ASSET_LICENSES.md`.
