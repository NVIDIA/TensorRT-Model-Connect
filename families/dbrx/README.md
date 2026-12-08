<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DBRX Family

Self-contained TensorRT-Model-Connect family for `DbrxForCausalLM` checkpoints (`model_type: "dbrx"`) serving the `text_continuation` Task.

## Scope

- Architecture: decoder-only Mixture-of-Experts Transformer with bias-free LayerNorm, fused QKV projection with optional `clip_qkv`, grouped-query attention with default RoPE, top-k softmax router with optional L1 normalization, and SwiGLU expert MLPs.
- Precision: strongly typed BF16 (default) or FP32 engine with FP32 normalization, attention, routing, expert SwiGLU, and LM-head arithmetic.
- Runtime: single-GPU TensorRT dual-profile (chunked prefill + single-token decode) with in-place KV cache updates and an embedded ICU/BPE ByteLevel tokenizer.
- Public interfaces: `trtmc` CLI and the C/C++ `TextContinuation` Task SDK.
