<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Qwen3-Next

**Status: experimental native execution.**
The complete pinned BF16 checkpoint builds and generates the expected coding
completion through the native Task, including repeated-request replay. A
fresh local build on SM100 measured 7.26e-7 maximum relative L2 error,
0.99999988 minimum cosine similarity, and agreement on all four top tokens
against the FP32 oracle. The premerge limits are 5% relative L2, 0.999 cosine
similarity, and 75% top-token agreement.

This family owns `Qwen/Qwen3-Coder-Next`, revision
`a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb`, through the
`Qwen3NextForCausalLM` / `qwen3_next` metadata contract.

The BF16 build consumes every checkpoint tensor and produces one engine per
hybrid decoder layer plus the final normalization and vocabulary projection.
TensorRT lowers all graph operations, including routed experts, gated attention,
and the Gated DeltaNet recurrence. The native Task owns tokenization, request
state, sampling, and the upstream single-user chat template.

The packed routed expert weights retain their BF16 checkpoint format. The graph
casts the selected weights to FP32 after gathering them. Routed and shared
expert activations, the weighted expert reduction, and the residual update use
FP32, as do the token mixers, router projection, and vocabulary head. The
runtime resolves ordered TopK ties using the reference CPU selection policy. If GPU selection differs, it repeats the layer with forced
expert IDs and commits the accepted forward's state.
Bundles built before this routing contract must be rebuilt.

The implemented execution contract is text generation, batch one, and one
GPU. The default built capacity is 1,024 tokens. The requested prompt plus
output budget must fit.
Prefill advances the same token recurrence as decode. This first path prioritizes
numerical validation; it does not implement batched prefill, tensor parallelism,
quantization, LoRA, or tool-call rendering.

Build using the family-owned public command:

```bash
trtmc qwen3_next build Qwen/Qwen3-Coder-Next \
  --revision a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb \
  --max-sequence-length 1024 --output qwen3-coder-next-bf16.bundle
```

Configure the source build with `TRTMC_BUILD_TESTS=ON` and build `trtmc`,
`trtmc_backend_trt`, `trtmc_model_qwen3_next`, `qwen3_next_logits_trace`,
`qwen3_next_tokenizer_probe`, `qwen3_next_routing_probe`,
`qwen3_next_pipeline_probe`, and `test_qwen3_next_sampler`. The tokenizer requires
ICU uc and i18n.

CTest runs the native sampler test. Run the pipeline retry, tokenizer, and
routing checks through the family pytest suite below. Set
`TRTMC_NATIVE_BUILD_DIR` to a source build configured with `TRTMC_BUILD_TESTS=ON`
to build each test executable on demand. This also works when
`TRTMC_RUNTIME_ROOT` points to an installed wheel, which contains production
libraries but no test executables. Without `TRTMC_NATIVE_BUILD_DIR`, pytest
uses the prebuilt test executables in `TRTMC_RUNTIME_ROOT`.

The family tests use the official Transformers 5.2.0 implementation as the
independent reference. The layer tests compare the DeltaNet/MoE and gated
attention/MoE layers against the upstream FP32 calculations. The end-to-end test uses the FP32 oracle to compare
full-vocabulary logits under teacher forcing and verifies native Task request
replay and tokenizer parity. The reference runs upstream decoder layers one
at a time on CPU to bound memory, using the same full-prompt prefill and
cached decode calls as the upstream model.
The checked-in threshold sidecar fixes numerical acceptance independently of
run results.

Diagnostic runs of the official BF16 model differed by up to 8.76% in
relative logits when switching only the CPU matrix backend. The FP32 reference
reproduced the same logits with either backend in the local comparison.

```bash
export TRTMC_QWEN3_NEXT_CHECKPOINT=/path/to/pinned/checkpoint
export TRTMC_RUNTIME_ROOT=$PWD/build
export TRTMC_BINARY=$TRTMC_RUNTIME_ROOT/trtmc
export TRTMC_NATIVE_BUILD_DIR=$PWD/build
# Optional: reuse an existing public-build bundle; provenance is checked.
export TRTMC_QWEN3_NEXT_BUNDLE=/path/to/qwen3-coder-next-bf16.bundle
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/qwen3_next/tests --e2e-model qwen3_next -q
```

A supplied bundle must record the manifest's checkpoint repository and revision
in its core provenance; a missing identity fails validation. Build from an
immutable Hugging Face cache snapshot to record that identity. Layer checks and
the E2E oracle both validate the selected checkpoint's revision provenance.

Validation requires enough CPU memory for one FP32 reference layer and enough
GPU memory for all native engines. Run reports and large artifacts belong
outside the source tree.
