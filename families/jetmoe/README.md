<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# JetMoE

JetMoE serves the `text_continuation` task for [JetMoE-8B](https://huggingface.co/jetmoe/jetmoe-8b).
The family recognizes the release's `JetMoEForCausalLM` and Transformers' `JetMoeForCausalLM` spelling.

The TensorRT network loads the BF16 checkpoint and uses FP32 attention, projections, normalization,
routing, and expert reductions. Attention routes query and output projections together and shares one
set of key and value heads across the routed slots. The native task supports greedy decoding with a
fixed BF16 KV cache, a single sequence of up to 4,096 tokens, and the checkpoint's embedded tokenizer.
