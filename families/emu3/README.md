# Emu3 image-conditioned chat

This family owns `BAAI/Emu3-Chat-hf` at revision
`414c0a163edad789827ee473a71b75c7de546347`. It implements the
`images_text_to_text` Task using FP32 TensorRT engines for the image VQ
encoder and causal language decoder.

The bundle accepts one 512 × 512 RGB image and a single user prompt. Native
pixels are interleaved float32 values in [0, 1] or UInt8 RGB. Pass one user
message with one image and one text part to the public C11 or C++17 SDK.
Rebuild older `vision_language_generation` bundles for the new primary Task. The published processor's
normalization, four-frame image repetition, spatial encoder, causal temporal
encoder, nearest-code quantization, image-to-text vocabulary map and row-end
tokens are retained. At this image size the processor's resize is an identity.
The native tokenizer implements the published GPT-2 byte-level BPE and one-turn
chat template, preserving Unicode and special-token behavior.

The fixed sequence capacity is 4,480 tokens, including 4,160 image placeholders,
chat framing, prompt and up to 128 new tokens. Generation is greedy, with the
published EOS token. The native decoder recomputes the causal prefix; it does
not retain a KV cache. Unsupported sampling, multiple images, image generation,
video, distributed execution, quantization and profile overrides are rejected.

```bash
python -m tensorrt_model_connect build /path/to/Emu3-Chat-hf -o emu3.bundle --family emu3 \
  --task images_text_to_text --precision fp32 \
  --max-sequence-length 4480 --image-height 512 --image-width 512
trtmc run emu3.bundle --image image.png --prompt 'Describe this image.' \
  --max-new-tokens 8 --runtime-root /path/to/runtime
```

Tests compare native prompt tokens, Unicode decoding and image normalization to
the published processor; small spatial, temporal, VQ and decoder stages to the
original model; every full-checkpoint image code to the reference; and native
Task and CLI generated tokens and text exactly. Repeated requests and recovery
after invalid requests exercise the native lifecycle.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/emu3/tests --e2e-model emu3 -q
```

The benchmark fixture `tests/data/checker.png` reproduces the synthetic checkerboard from the existing checkpoint test.
