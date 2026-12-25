# ImageGPT

Native image-token features for `openai/imagegpt-small` at revision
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
model head. It supports one image and the checkpoint resolution; custom
resolutions, batching, quantization, and KV caches are rejected.

## Precision

`--precision fp16` (the default) runs the linear layers and QuickGELU in
float16. The residual stream (it reaches about 25,000), the RMS
normalizations, the attention scores, softmax and context, and the output stay
float32: float16 attention changes the features (token cosine 0.72 to FP32).
`--precision fp32` runs every layer in float32 (TF32 off).

TensorRT 11.5, one image, CUDA graph, 100 held-out COCO val2017 images,
compared with Transformers FP32:

| | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| Engine time | 7.10 ms | 2.91 ms | 6.76 ms | 2.80 ms |
| Plan size | 293 MiB | 150 MiB | 293 MiB | 150 MiB |
| Lowest per-image feature cosine | 1.000000 | 0.99998 | 1.000000 | 0.999996 |
| Max absolute feature error | 1e-4 | 0.53 | 1e-4 | 0.17 |
| Nearest neighbour top-1 / top-5 same as FP32 | 100% / 100% | 100% / 99.6% | 100% / 100% | 100% / 100% |

The nearest-neighbour rows search the mean-pooled features of the 100 images.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/imagegpt/tests --e2e-model imagegpt -q
```

The E2E runs one case per precision: FP32 within `atol=1e-3`, fp16 within
`atol=0.1` and a per-token cosine of at least 0.9999 (measured 0.03 and
0.99999).

Set `TRTMC_IMAGEGPT_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The E2E compares every feature
against Transformers for a nonsquare image and its mirror. A separate CPU test
compares native color IDs with the reference processor at three resize shapes.
