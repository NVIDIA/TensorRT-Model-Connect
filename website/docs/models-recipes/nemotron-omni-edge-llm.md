---
title: Nemotron Omni
---

import Link from '@docusaurus/Link';

# Nemotron Omni

<Link to="/models-recipes/model-recipes/families/nemotron-omni">Nemotron Omni model reference</Link>

The `nemotron_omni` family owns the officially documented prepared
`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` checkpoint. It implements
text, image, acoustic and temporal-video reasoning using native TensorRT Python
graph construction and the Model Connect C++ runtime, without ONNX.

Optional Edge-LLM 0.11.0 offload is family-owned. Compatible source or wheel
Python tools use the existing CMake native SDK discovery contract. Text/image
tasks may use Edge; audio/video tasks select native directly, before Edge
preparation. Failed Edge preparation for eligible tasks warns and retries native
once. Publication and inference failures do not switch backends.

```sh
python -m tensorrt_model_connect build /path/to/Nemotron-Omni \
  --family nemotron_omni --task vision_language_generation \
  --precision fp16 --quantization nvfp4 --max-sequence-length 4096 \
  -o nemotron-omni.bundle
```

With the default Edge-enabled 0.12.1 SDK, the family-specific
`trtmc nemotron_omni build` command accepts `--edge-builder-python`.
Use the interpreter containing the matching wheel- or source-installed Edge
builder. The builder and the linked C++ SDK must have the same patch version;
do not reuse a 0.12.0 bundle with a 0.12.1 runner. A Python wheel alone does
not provide Model Connect's linked C++ SDK.
Text and image use the direct builder. An ONNX-enabled SDK can additionally
build audio and image/audio bundles: the family exports only the acoustic
component and invokes the installed `audio_build`. Video and aligned audio/video
stay native. See the family recipe below for the full command.

## Evidence boundaries

The native build and all six public task modes execute. A replay with the
corrected native decoder and retained media plans passed all six questions in
the earlier fixture. That replay is not a fresh build or a result for a later
prompt. The native premerge case builds and executes the complete model. Original free-form image, video and image/audio accuracy
failures remain recorded and runnable, not reclassified as captioning passes.

The 0.11 public Model Connect Edge build and original text/image executions also
succeeded: text passed quality, while the free-form image case failed the gate.
That 0.11 run did not exercise the revised factual image question. Direct
Edge audio and typed-video execution errors remain separate known limitations.
With Edge 0.12.0, both the text case and the factual image case matched
the independent reference exactly on SM103. The direct acoustic engine failed
at TensorRT enqueue; a released-runner control changing only the acoustic
engine to an ONNX-built one matched the audio and image/audio references
exactly. The public Model Connect hybrid bundle then matched the independent
reference tokens for all four tested modes: text, image, audio, and
image/audio. Typed video failed Edge placeholder validation and stays native. A
fresh native SM103 build ran all six modes. Five passed; aligned audio/video
missed the gate on the old free-form prompt (NED 0.1887 against 0.15). The
[current native fixture](https://github.com/NVIDIA/TensorRT-Model-Connect/pull/2633)
asks for the road direction and verbatim speech with the same threshold. Component tests and scoped
factual answers are not catalog-wide qualification.

On SM120 with TensorRT 11.5.0.63 and CUDA 13.5, the 0.12.1
`image_audio_text_to_text` build used the direct language/vision engines and
ONNX-built acoustic engine. Text, image, audio, and image/audio all matched
the pinned vLLM reference tokens exactly at capacity 4096. This is an
Edge-backed result, not evidence for native execution or typed video.

On GB200 (CUDA 13.4, TensorRT 11.4.0.106), a fresh 0.12.1 NVFP4
`vision_language_generation` bundle matched the text and image reference
tokens in two separate loads. On that bundle, Model Connect's greedy text
outputs matched the released Edge CLI at repetition penalties 1.0 and 2.0.
The two penalties produced different token sequences.

The released runner accepted the reference image but rejected the four-frame
video before generating any tokens (`EDGELLM_BAD_MEDIA_COUNT` during
placeholder expansion). Request a native video or audio/video task for these
inputs. A sequence of independent image requests is not a video substitute.

On the SM120 stack above, a fresh pure TensorRT native bundle passed all six
current cases, including real video and aligned audio/video. Image/audio had
normalized edit distance 0.0137 against the 0.15 limit; the other five
matched the reference tokens.

Small native FP8 and NVFP4 projections execute correctly on Ada; lack of FP4
acceleration alone is not a correctness restriction. TensorRT rejects these
FP8-containing graphs on A30. These component observations are not full-model
qualification or a family-owned GPU allowlist.

See the [family-owned recipe](https://github.com/NVIDIA/TensorRT-Model-Connect/blob/main/families/nemotron_omni/README.md)
for pinned checkpoint details, public task bindings, capacity/timing contracts,
installation behavior and reproducible owning validation.
