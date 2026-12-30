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

## FP8 quantization

`--quantization fp8` quantizes the 196 decoder projections listed in
`quantization.py` (q, k, v, o, gate, up and down of every layer): FP8 weights
with one scale per tensor, and static input scales calibrated once on 64 ChartQA
validation charts and stored in `fp8_activation_scales.json`. The `down_proj`
inputs of layers 0, 5 and 26 are more than 20 times the median and stay BF16.
The vision tower and the tied embedding and LM head stay BF16.

Measured with TensorRT 11.5 on the same 42 images, against Transformers BF16
(quality on B200; B300 gives the same FP8 numbers):

| Build | Bundle (MiB) B200 / B300 | KL mean | KL p99 | Top-1 | Same output |
|---|---|---|---|---|---|
| BF16 | 5,795 / 4,770 | 0.00069 | 0.0063 | 99.2% | 78.6% |
| FP8 | 4,488 / 3,464 | 0.0067 | 0.068 | 98.2% | 50.0% |

| Time (ms) | Decoder run, 437 rows | 48-token request (GPU) | Native chart request: prefill / per token |
|---|---|---|---|
| B200 BF16 | 4.7 | 245 | 75 / 8.2 |
| B200 FP8 | 3.9 | 206 | 74 / 7.0 |
| B300 BF16 | 4.1 | 216 | 105 / 9.2 |
| B300 FP8 | 3.8 | 200 | 111 / 8.7 |

Keeping `down_proj` in BF16 lowers the KL to 0.0055 at a smaller size gain.
The FP8 E2E cases also compare the first 16 tokens of a long description with
the reference; with input scales 0.3 or 0.1 times the calibrated ones they fail.
