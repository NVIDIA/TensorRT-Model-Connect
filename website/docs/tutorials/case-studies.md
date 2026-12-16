---
title: Case Studies
slug: /tutorials/case-studies
description: Build and run specific checkpoints for text, multimodal reasoning and robot policies.
---

Choose a checkpoint below for its build commands, runtime inputs and validation results. Browse [Model Recipes](../models-recipes/model-recipes.md) for a reference by family or task.

## Vision and multimodal reasoning

- **[Cosmos3-Edge](../models-recipes/cosmos3-edge-llm.md)** — Reason over text, images and video with the Cosmos3-Edge checkpoint.
- **[InternVL](../models-recipes/internvl-edge-llm.md)** — Build a vision-language bundle and check image and text outputs with the selected SDK.
- **[Nemotron Omni](../models-recipes/nemotron-omni-edge-llm.md)** — Choose a native or Edge route for text, image, audio and video inputs.
- **[Phi-4 Multimodal](../models-recipes/phi4-multimodal-edge-llm.md)** — Run the original vision checkpoint and compare image-answer checks across backends.

## Text generation and translation

- **[Gemma 4](../models-recipes/gemma-edge-llm.md)** — Build a standalone model or pair a text model with its draft checkpoint.
- **[Hunyuan](../models-recipes/hunyuan-edge-llm.md)** — Build Hy-MT2 and translate a prompt with its chat template.
- **[Llama](../models-recipes/llama-edge-llm.md)** — Build a Llama text bundle and an EAGLE3 target-and-draft pair.
- **[Mistral](../models-recipes/mistral-edge-llm.md)** — Build a prepared GPTQ W8A16 checkpoint with FP16 compute.
- **[Muse-Glimmer](../models-recipes/muse-glimmer-edge-llm.md)** — Compare ordinary generation, a DFlash chain and a DFlash2 tree.
- **[Nemotron Bolt-74B](../models-recipes/nemotron-bolt-edge-llm.md)** — Select ordinary generation or supply a LiLiCorr draft for speculative decoding.
- **[Nemotron-H](../models-recipes/nemotron-h-edge-llm.md)** — Build Nano and Lightning profiles and inspect which decoding modes each supports.
- **[Qwen3.8 Flash-Next](../models-recipes/qwen-flash-next-edge-llm.md)** — Build a prepared NVFP4 checkpoint and choose the lookup-table residency.

## Robot policies

- **[GR00T N1.7 on Isaac LIBERO-10](../models-recipes/groot-isaac-libero10.md)** — Build the LIBERO-10 policy and pass camera images, state and instructions to its action interface.
- **[Pi0.5](../models-recipes/pi05-edge-llm.md)** — Build the openpi policy and produce a chunk of robot actions.
