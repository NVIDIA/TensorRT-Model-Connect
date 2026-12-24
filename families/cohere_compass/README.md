# Cohere Compass

The family builds CohereLabs/North-Micro-Vision-Instruct as a BF16 TensorRT
bundle for the `images_text_to_text` Task. Generation accepts one RGB image
and one user message, with deterministic greedy decoding on one GPU. The bundle
runs the decoder over the full prefix at each generation step.
Images above the 4,096-patch vision profile are resized to fit the profile.
For this checkpoint the resized image is capped at 1,048,576 pixels.

```sh
python -m tensorrt_model_connect build CohereLabs/North-Micro-Vision-Instruct \
  --precision bf16 --output north-micro-vision.bundle
trtmc run north-micro-vision.bundle --runtime-root "$TRTMC_RUNTIME_ROOT" \
  --image path/to/image.png --prompt "Describe this image." --max-new-tokens 16
```

The premerge E2E runs offline with the checkpoint pinned in the manifest.
`tests/generate_reference.py` independently reproduces the OCR and color
references with Transformers 5.16.0. Fixture licensing is in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md).

## Precision

Every GEMM (the projections, the attention products and the tied LM head) takes
BF16 operands with FP32 accumulation, as the BF16 reference does. Norm
statistics, rotary products, Softmax and the residual adds stay FP32. Earlier
bundles ran the GEMMs on FP32 copies of the BF16 weights.

Measured with TensorRT 11.5 on 42 images (40 ChartQA test charts with three
prompts in turn and the two test fixtures, 1,529 tokens). Each token is scored
against Transformers BF16 given the same earlier tokens:

| GEMMs | Vision plan (MiB) | KL mean | Top-1 B200 / B300 | Same output B200 / B300 |
|---|---|---|---|---|
| FP32 (before) | 2,055 | 0.00057 | 99.4% / 99.6% | 83.3% / 78.6% |
| BF16 | 1,036 | 0.00069 | 99.2% / 99.2% | 78.6% / 76.2% |

| GPU time (ms) | Vision, one chart | Decoder run, 437 rows | 48-token request |
|---|---|---|---|
| B200 FP32 GEMMs | 55.6 | 5.4 | 332 |
| B200 BF16 GEMMs | 6.5 | 4.7 | 245 |
| B300 FP32 GEMMs | 51.2 | 4.7 | 295 |
| B300 BF16 GEMMs | 6.4 | 4.1 | 216 |

The bundle shrinks from 6,814 to 5,795 MiB on B200 (5,789 to 4,770 MiB on
B300). A native request for the same chart takes, as prefill and then per
generated token: B200 127 and 8.8 ms before, 75 and 8.2 ms now; B300 152 and
9.9 ms before, 105 and 9.2 ms now. The decoder recomputes the whole prefix at
every generated token, so its time grows with the image and the answer.
