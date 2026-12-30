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
`a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb`, and its published FP8 release
`Qwen/Qwen3-Coder-Next-FP8`, revision
`da6e2ed27304dd39abadd9c82ef50e8de67bdd4c` (see [Quantization](#quantization)),
through the `Qwen3NextForCausalLM` / `qwen3_next` metadata contract.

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
LoRA, or tool-call rendering. Quantization is limited to the weight storage
described in [Quantization](#quantization).

Build using the family-owned public command:

```bash
trtmc qwen3_next build Qwen/Qwen3-Coder-Next \
  --revision a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb \
  --max-sequence-length 1024 --output qwen3-coder-next-bf16.bundle
trtmc qwen3_next build Qwen/Qwen3-Coder-Next-FP8 \
  --revision da6e2ed27304dd39abadd9c82ef50e8de67bdd4c --quantization fp8 \
  --max-sequence-length 1024 --output qwen3-coder-next-fp8.bundle
```

## Quantization

`--quantization fp8` builds the publisher's FP8 release
`Qwen/Qwen3-Coder-Next-FP8` (the default stays `none`; a checkpoint that
stores FP8 weights requires it). That checkpoint stores E4M3 weights with one
BF16 inverse scale per 128x128 block for the routed experts, shared experts,
attention and Gated DeltaNet projections; the router, shared-expert gate,
`in_proj_ba`, convolution, norms, embedding and `lm_head` stay BF16. Its
dynamic per-token activation scheme cannot be built by TensorRT, so this family
keeps its FP32 activations and reuses only the stored weights, bit for bit:

| Part | Engine storage and math |
|---|---|
| Routed experts (95% of the weights) | E4M3 bank; a unit-scale Dequantize fused with the expert Gather widens only the ten selected experts, then the block scales are applied in FP32 |
| Dense FP8 projections | exact FP32 product of E4M3 code and block scale, formed while building (same storage as the BF16 build) |
| Everything else | unchanged from the BF16 build |

The FP8 path therefore runs the FP8 model's exact weights with the BF16 build's
numerics: the E2E case compares it with the upstream layers in FP32 on the same
dequantized weights. Measured with TensorRT 11.5, the native Task, batch one,
1,024-token capacity, greedy decode of 128 tokens after 37- and 18-token
prompts (medians of four runs per GPU):

| GPU | Decode BF16 / FP8 | 37-token prompt | Bundle |
|---|---|---|---|
| B200 | 38.5 / 36.0 ms per token (1.07x) | 1,407 / 1,317 ms (1.07x) | 152.3 / 80.3 GiB |
| B300 | 48.3 / 45.9 ms per token (1.05x) | 1,743 / 1,647 ms (1.06x) | 152.3 / 80.3 GiB |

Decode is bound by host-driven per-layer execution as much as by weight reads,
so halving the expert bytes gives 1.05x to 1.07x. Teacher-forced on 16
held-out Python source chunks of 256 tokens, against the BF16 engine (which
matches the FP32 oracle within 1e-6), the FP8 engine has a mean KL of 0.0097
(p99 0.17), 98.2% to 98.3% top-1 agreement and a perplexity of 1.689 (BF16
engine 1.697), the same on B200 and B300, with no non-finite logit.

NVFP4 was measured and is not used: routed experts quantized from the BF16
checkpoint while building (16-element E4M3 block scales and one FP32 scale per
expert, ModelOpt formulas, two fused Dequantize layers in front of the Gather,
FP32 activations) give a 62.3 GiB bundle and decode at 37.4 ms per token on
B200 and 44.6 ms on B300 (0.96x and 1.03x FP8), but a mean KL of 0.039 (4.0x
FP8), 96.7% top-1 agreement and a perplexity of 1.728. There is no NVIDIA or
Qwen NVFP4 release of this model.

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
cached decode calls as the upstream model. The FP8 case
(`qwen3-next-fp8-logits`) builds the FP8 checkpoint with `quantization=fp8` and
gives the oracle the same checkpoint with each E4M3 weight multiplied by its
block scale in FP32; it also bounds the bundle size so the expert bank must stay
8-bit.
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
# FP8 case: the pinned Qwen/Qwen3-Coder-Next-FP8 snapshot.
export TRTMC_QWEN3_NEXT_FP8_CHECKPOINT=/path/to/pinned/fp8/checkpoint
# Optional: reuse existing public-build bundles; provenance is checked.
export TRTMC_QWEN3_NEXT_BUNDLE=/path/to/qwen3-coder-next-bf16.bundle
export TRTMC_QWEN3_NEXT_FP8_BUNDLE=/path/to/qwen3-coder-next-fp8.bundle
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
