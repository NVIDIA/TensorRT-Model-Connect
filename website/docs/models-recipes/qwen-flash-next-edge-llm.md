---
title: Qwen3.8 Flash-Next NVFP4 with Edge-LLM
---

import Link from '@docusaurus/Link';

<Link to="/models-recipes/model-recipes/families/qwen3-8-flash-next">Qwen3.8 Flash-Next model reference</Link>

This example uses the prepared `nvidia/Qwen3.8-Flash-Next-NVFP4` checkpoint
in its default mode, without a draft. The `fp16` option selects activation precision; it does not
convert the prepared NVFP4 expert weights or the FP8 lexical table.

```sh
trtmc qwen3_8_flash_next build nvidia/Qwen3.8-Flash-Next-NVFP4 \
  --revision fc694b54fb0174e0913e6adf86691ef85a4ead47 \
  --task vision_language_generation --precision fp16 --max-sequence-length 8192 \
  --edge-builder-python /path/to/edge-env/bin/python -o flash-next.bundle
trtmc run flash-next.bundle --prompt 'List the first ten prime numbers.' \
  --use-chat-template true --enable-thinking false --max-new-tokens 64
```

Use a builder interpreter and Model Connect C++ SDK for the same Edge release.
With 0.12.1, add `--mtp-seq-len 4` to build the embedded predictor, or
`--execution-variant dflash --companion draft=/path/to/Qwen3.8-Flash-Next-DFlash2`
for the external block-8 predictor. Do not combine these options. The 0.12.0
Edge path is ordinary-only. See the [family README](https://github.com/NVIDIA/TensorRT-Model-Connect/blob/main/families/qwen3_8_flash_next/README.md)
for the companion revision and validation scope.

The default Edge lookup table is GPU-resident. Add `--edge-ple-residency cached`
at build time for the released row-cached policy: Edge keeps the table on the host
and stages the rows it needs. Edge documents this policy for Jetson Thor. This
option changes storage, not the model weights or decoding algorithm.

Edge preparation failures warn and select the native TensorRT builder; inference
errors are reported rather than retried on a different backend. Both routes
build self-contained bundles. Budget for the original checkpoint, the bundle,
and temporary build and inference files.

The native fallback accepts at most `min(1024, max_input_length)` visual tokens
per request, shared across all images and video frames. A larger language
context does not increase this visual limit. If provider-sized media would
exceed it, the runtime reports the limit rather than silently resizing or
dropping content.

The full-checkpoint tests used three requests: text, a still image, and an
ordered video. With the resident table on GB300, Edge 0.12.1 matched all three
references in ordinary, MTP4, and DFlash2 chain decoding. The native fallback
also matched them on SM80. Each speculative run verified proposals for all
three requests. These checks do not qualify row-cached Edge execution, other
platforms, or performance. See the [family validation scope](https://github.com/NVIDIA/TensorRT-Model-Connect/blob/main/families/qwen3_8_flash_next/README.md#validation-scope)
for the earlier row-cached video failure.
