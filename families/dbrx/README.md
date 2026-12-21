<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DBRX Family

Self-contained TensorRT-Model-Connect family for `DbrxForCausalLM` checkpoints (`model_type: "dbrx"`) serving the `text_continuation` Task.

## Scope

- Architecture: decoder-only Mixture-of-Experts Transformer with bias-free LayerNorm, fused QKV projection with optional `clip_qkv`, grouped-query attention with default RoPE, top-k softmax router with optional L1 normalization, and SwiGLU expert MLPs.
- Precision: strongly typed BF16 (default) or FP32 engine with FP32 normalization, attention, routing, expert SwiGLU, and LM-head arithmetic.
- Runtime: single-GPU TensorRT dual-profile (chunked prefill + single-token decode) with in-place KV cache updates and an embedded ICU/BPE ByteLevel tokenizer.
- Public interfaces: `trtmc` CLI and the C/C++ `TextContinuation` Task SDK.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family.

- The tested checkpoint, `hf-internal-testing/tiny-DbrxForCausalLM`, has random
  weights: 4.9M parameters, width 24, 2 layers and 16 experts of width 24.
  Over 98% of its weights are the token embedding and the LM head
  (100352 x 24 each). Its GEMMs are too small for FP8 or NVFP4 to change speed,
  and random weights give no meaningful quality number for a quantized build.
- Full DBRX (width 6144, 40 layers, 16 experts of width 10752, top-4) has 132B
  parameters, about 263 GB in BF16. That does not fit the memory of one B200,
  and this family builds a single GPU only (no tensor parallelism). The original
  DBRX checkpoints are not publicly downloadable from the Hugging Face Hub
  (checked 2026-12-18), and no FP8 or NVFP4 export of DBRX in a format this
  family can read exists.
- Revisit when a full DBRX checkpoint is supported: FP8 expert weights (about
  132 GB) would let it fit one B200, but the calibration and the BF16 reference
  need more than one GPU.
