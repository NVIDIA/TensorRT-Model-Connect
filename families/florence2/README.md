# Florence-2 Base

This family builds the original Microsoft Florence-2 Base checkpoint for one
image and the explicit `<CAPTION>` prompt. It uses two TensorRT engines
and greedy decoding with the checkpoint's special tokens and trigram rule.
The decoder uses the growing prefix, with a capacity of 32 tokens by default.

```sh
trtmc run florence-2-base.bundle --image picture.jpg --prompt '<CAPTION>'
```

The engines build in FP16 by default; `--precision fp32` keeps the FP32
engines. The engine inputs and outputs (pixels, encoder states, logits) stay
FP32. An FP16 build exports the modules on the GPU.

Measured with TensorRT 11.5 (one request through the C SDK, street fixture,
14 tokens, including preprocessing):

| GPU | FP32 | FP16 | Speedup |
|---|---|---|---|
| B200 | 47.8 ms | 25.6 ms | 1.9x |
| B300 | 59.1 ms | 34.1 ms | 1.7x |

The encoder runs 4.3x to 4.8x faster and a decoder step 2.5x to 2.6x faster;
the bundle shrinks from 887 to 524 MiB. On 200 COCO validation images the FP16
captions equal the Transformers FP32 captions on 95% to 98.5% of the images,
the next token under teacher forcing agrees on 99.6% to 99.9% of the steps
(mean KL at most 3e-5), and no logit is non-finite.

The checkpoint must include the original `model.safetensors`, processor and
tokenizer files. The exporter translates the parameter keys and requires
strict loading. It uses the built-in Transformers implementation.

The checkpoint test reads the pinned Microsoft snapshot and its three reference
Python files from the local Hugging Face cache. `TRTMC_FLORENCE2_MODEL_DIR` can
point directly to that snapshot. Run the following setup to install the reference
dependencies in a separate interpreter. For an existing interpreter with the
same requirements, set `TRTMC_FLORENCE2_REFERENCE_PYTHON` to its path.

```sh
MODEL=florence2 python -m tools.ci pipeline setup
pytest families/florence2/tests --e2e-testcase florence-2-base-caption
```

The street and person fixtures come from the repository's YOLOv5 and Sapiens2
tests. The test compares captions and generated token IDs through the native
CLI and public C and C++ SDKs, including repeated requests on the same model,
for the FP16 and the FP32 build (`--e2e-testcase florence-2-base-fp16-caption`).

## FP8 quantization study (not shipped)

FP8 on top of the FP16 default was measured with TensorRT 11.5 on B200 and B300
and is not shipped: a caption request gets at most 1.03x faster, and FP8 changes
3x to 14x more captions than FP16 against the Transformers FP32 model.

Setup: self-quantized from the checkpoint weights (per-tensor FP8 weights,
static per-tensor activation scales `amax / 448`, max over 128 COCO images
captioned greedily, so the decoder sees decode-time inputs), FP8 Quantize and
Dequantize in front of the linear layers in the ONNX graph, FP16 Dequantize.
The convolutions, the projector and the output head stay FP16. Quality is on
200 other COCO validation images: the share of greedy captions equal to the
Transformers FP32 caption and the mean KL of the next-token distribution under
teacher forcing.

| Quantized linears | Encoder B200 / B300 | Decoder step B200 / B300 | Bundle | Same caption B200 / B300 | Mean KL |
|---|---|---|---|---|---|
| none (FP16) | 3.17 / 3.30 ms | 0.49 / 0.47 ms | 524 MiB | 98.5% / 96.5% | 6e-6 to 3e-5 |
| DaViT (96) | 3.15 / 3.05 ms | 0.50 / 0.48 ms | 448 MiB | 87.5% / 87.5% | 9.5e-4 |
| BART encoder (36) | 3.21 / 3.24 ms | 0.51 / 0.47 ms | 484 MiB | 90.5% / 89.5% | 2.5e-4 to 2.8e-4 |
| BART decoder (60) | 3.13 / 3.35 ms | 0.45 / 0.44 ms | 471 MiB | 86.5% / 87.0% | 7.4e-4 to 7.8e-4 |
| BART encoder and decoder (96) | 3.21 / 3.36 ms | 0.47 / 0.45 ms | 431 MiB | 88.0% / 84.0% | 1.1e-3 |
| all (192) | 3.12 / 2.99 ms | 0.47 / 0.44 ms | 356 MiB | 79.5% / 80.0% | 1.7e-3 to 1.8e-3 |

The FP8 plans run FP8 GEMMs (plan inspector), and no logit is non-finite. The
GEMMs are small (590 encoder tokens, 32 decoder rows), so FP8 saves at most
0.75 ms of GPU time in a 14-token caption, against a request of 25.6 ms (B200)
and 34.1 ms (B300); only the bundle gets up to 32% smaller.
