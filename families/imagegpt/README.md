# ImageGPT

Native FP32 image-token features for `openai/imagegpt-small` at revision
`10c8a8402cf80c0eaaf31fb5bc86012b34169481`.

The native image path resizes the complete RGB image to 32×32 with
Pillow-compatible bilinear filtering, normalizes pixels to [-1, 1], and assigns
each pixel to its nearest checkpoint color cluster. It evaluates the 24-layer
causal transformer with learned absolute positions, RMS-style normalization
without mean subtraction, and QuickGELU. The output retains all 1024 rows of
the final normalized hidden state in row-major pixel order.

The task is `image_to_token_features`. Each row is a one-pixel patch token on
the 32×32 grid, with its corresponding normalized original-image footprint.
There is no class row. This task does not generate images or run the language
model head. It supports one image, the checkpoint resolution, and FP32 only;
custom resolutions, batching, quantization, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/imagegpt/tests --e2e-model imagegpt -q
```

Set `TRTMC_IMAGEGPT_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The E2E compares every feature
against Transformers for a nonsquare image and its mirror. A separate CPU test
compares native color IDs with the reference processor at three resize shapes.
