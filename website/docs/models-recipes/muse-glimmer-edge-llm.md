---
title: Muse-Glimmer with Edge-LLM
---

import Link from '@docusaurus/Link';

# Muse-Glimmer with Edge-LLM

<Link to="/models-recipes/model-recipes/families/muse-glimmer">Muse-Glimmer model reference</Link>

The `muse_glimmer` family owns Edge selection, ONNX commands, paired execution
and native TensorRT fallback. Build on the target device. Both paths preserve
the prepared checkpoint's NVFP4/MXFP8 recipe and the requested draft.

Enable Edge to use the default 0.12.1 SDK. Rebuild bundles from older releases
for the matching runner. For the earlier text offload, select
`-DTRTMC_EDGELLM_RELEASE=0.11.0` and use a compatible SM120 SDK.
For 0.12, also set
`-DTRTMC_EDGELLM_ONNX=ON -DTRTMC_EDGELLM_ALL_KERNELS=ON`: ONNX tools alone
do not satisfy Muse's kernel requirement. Provision the SDK from pinned Edge
source on the target GPU. A packaged runner uses its own SDK; for a standalone
runner, set `CMAKE_PREFIX_PATH` to the corresponding Model Connect SDK installation.
The family option `--edge-builder-python /absolute/path/to/python`
selects a matching wheel or source-installed exporter; it does not replace the
C++ SDK. For the 0.12.1 exporter, use a matching source install or the published
`tensorrt-edgellm[onnx]==0.12.1` wheel. The 0.12 path uses the installed SDK's GPU architectures.

For ordinary generation, leave `--execution-variant` at its default.
For a block-16 chain, use `--execution-variant dflash --companion /models/matched-draft`.
For a greedy DFlash2 tree, use `--execution-variant dflash_tree` with the matched
`incoai/Muse-Glimmer-30B-DFlash2` companion. The tree has up to four children
per node and 32 verification nodes including the anchor. Model Connect does
not substitute the chain or ordinary decoding for an explicit tree request.

## 0.12.1 qualification

| Prepared NVFP4 text configuration | Edge 0.12.1 | Native TensorRT |
| --- | --- | --- |
| Ordinary | Passed both thinking modes | Passed both thinking modes |
| DFlash V1 chain | Passed both modes and matched every target-only token on the same paired engines | Passed on a larger SM100, matching all 37 direct and 210 thinking-mode target tokens. The paired bundle built but ran out of memory at load on a 32 GiB SM120. |
| DFlash V2 chain | Passed both modes and matched every target-only token on the same paired engines | Passed both modes on SM103 and matched all 38 direct and 171 thinking-mode target tokens |
| DFlash V2 tree | Runnable, not accuracy-qualified. Thinking off matched all 41 target tokens; thinking on diverged at token index 60 (206 vs. 197 tokens) and missed the required ice/crystal term. The standalone Edge CLI reproduced both rendered answers. | Passed both modes on SM103 and matched all 38 direct and 171 thinking-mode target tokens |

With thinking enabled, the tree answered “solid water” instead of the test’s required “ice” or “crystal.” That wording is not a scientific contradiction; the independent token comparison still shows a speculative decoding difference. The adapter warns when it publishes the prepared NVFP4 tree bundle but does not block execution.

The registered ordinary NVFP4 test also passed on SM120 using the published ONNX-extra wheel without a builder-interpreter override. Bundle inspection confirmed that Edge ran.

The original FP16 tests cover two science answers (thinking off and on), two still-image colors, and both video orders. Each configuration below passed all six on both backends. Each speculative configuration also matched its own target-only token IDs on all six. Those checks do not establish visual-encoder parity.

| Original FP16 decoding | Edge: visual encoder vs. eager reference | Native (SM103): visual encoder vs. eager reference |
| --- | --- | --- |
| Ordinary | SM100: not measured in the retired full-model bundle. A separately rebuilt ordinary encoder missed the gate (maximum absolute difference 0.9140625). | Missed (0.6875) |
| DFlash V1 chain | SM100: missed (0.640625) | Missed (0.6875) |
| DFlash V2 chain | SM100: missed (0.890625) | Missed (0.6875) |
| DFlash V2 tree | SM103: missed (1.125) | Missed (0.6875) |

The comparison uses the original weights on a fixed 4×8 patch grid with FP16 absolute and relative tolerances of 0.02. The numbers are maximum absolute differences, not error rates on generated answers. The visual limitations do not disable the model.

These checks do not qualify image or video execution on the prepared checkpoint.
A native capacity failure does not invalidate the Edge result or imply that
all GPUs of the same architecture lack sufficient memory.

## 0.12.0 results

All six documented target and chain combinations built and ran through both Edge and native
TensorRT: the original FP16 and prepared NVFP4 checkpoints, each in ordinary,
DFlash V1 and DFlash V2 chain modes. **They are not all accuracy-qualified.**

- **Original FP16:** Both routes distinguished opposed image colors and both
  video orders in all three modes. On both routes, each draft matched its own
  target-only engine on all six greedy text and media requests. The
  scientific check scores direct answers when thinking is disabled, because
  the template has already opened the public channel.
  The DFlash2 tree passed all four media checks and the thinking-enabled
  science check on both routes. Native matched target-only IDs on all six
  requests; Edge matched on five, with a comma instead of a newline between
  the two correct video colors. The earlier test expected a generated
  header even with thinking disabled; neither tree route generated one.
- **Prepared NVFP4:** Text only. Both native pairs matched their respective
  targets; both released Edge pairs showed a same-engine greedy discrepancy.
  The DFlash2 tree also ran on both backends. Its native output matched its own
  target with thinking off and on; the Edge tree differed from target-only
  execution. The earlier test counted the absent header as a failure with thinking
  disabled. Separately, the Edge route missed a required term with thinking
  enabled.
  A result on this checkpoint does not qualify media execution.

For native image and video requests, the processor's resized patch grid must
fit the bundle's visual profile. If the processor's rounded fallback exceeds
that profile, native execution reports the limit instead of silently reducing
the image to a single token.

See the [family-owned recipe](https://github.com/NVIDIA/TensorRT-Model-Connect/blob/main/families/muse_glimmer/edge_llm/README.md)
for commands, dependency requirements, precision/profile boundaries and
qualification limitations.
