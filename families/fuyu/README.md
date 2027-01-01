# Fuyu

The Fuyu family runs the original [Fuyu-8B](https://huggingface.co/adept/fuyu-8b)
checkpoint in BF16 with TensorRT through the `images_text_to_text` Task.
The decoder conditions on raster-ordered RGB patches and one user prompt.
It inserts one image newline per patch row and greedily generates until
the checkpoint EOS or the requested token limit.

The native Task accepts one contiguous RGB image and one text part in a single
user message. The processor preserves aspect ratio, resizes to fit 1920 × 1080
and pads partial 30 × 30 patches. The build defaults to a 4096-token context
and supports an explicit limit up to the checkpoint context. The sequence budget
includes the image, prompt and generated tokens. Quantization, tool calls and
grounding coordinate prompts are outside this implementation.

```bash
trtmc build /path/to/fuyu-8b --task images_text_to_text --precision bf16 --output fuyu.bundle
trtmc run fuyu.bundle --image example.png --prompt $'What is shown in the image?\n' --max-new-tokens 16
```

The patch projection and the decoder projections run as BF16 GEMMs. The norms, RoPE,
attention scores and probabilities, the squared ReLU, the residual sum and the output
head run in FP32; the FP32 head keeps near-tied logits in order for the greedy argmax.

The linked checkpoint is distributed under CC-BY-NC-4.0. The bundle is built
locally from the upstream files. The premerge cases compare native greedy token
IDs and text to Transformers and capture the same PNG supplied to both.
