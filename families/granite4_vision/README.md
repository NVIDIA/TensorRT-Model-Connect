# Granite Vision 4.1

This family owns `ibm-granite/granite-vision-4.1-4b`, revision
`37d591f06319e8f1638b5adcf58bdf50e0f84f7a`, through the public C11 and C++17 `images_text_to_text` v1.0 Task and `trtmc run --image`. Supply one user message with the image followed by ordinary text. The image may use packed uint8 RGB or float32 RGB in [0,1]. The result owns the decoded text and newly generated IDs after the model is released. The builder accepts the earlier `vision_language_generation` Task name explicitly, and those bundles remain loadable.

The profile uses one 384×384 RGB image. The default `--precision bf16` runs every projection as a BF16 GEMM
between FP32 activations; attention, norms, residuals and the language-model head stay FP32. `--precision fp32`
keeps every GEMM in FP32. `--precision bf16 --quantization fp8` runs the language decoder projections as FP8
GEMMs (see Quantization). The encoded prefix
(including image and chat-template tokens) and requested greedy output share a
512-token capacity. The family applies the published one-turn chat template and its default system
message to the supplied prompt. The published processor produces two identical
views at this size. All four layerwise and four spatial Q-Former projectors,
image newline packing, eight deepstack injections and scaled Granite decoder
run through TensorRT. CPU image conversion and byte BPE are family owned.
The existing template and thinking flags always leave the published one-turn format in place. Custom system messages, tag expansion, larger or nonsquare images, sampling, sharding and other quantization formats
are outside this profile. Native execution requires no Python or PyTorch.

Install the family requirements and test requirements and cache the pinned
checkpoint or set `TRTMC_GRANITE4_VISION_MODEL_DIR` to its local directory.
Configure the native project with `TRTMC_BUILD_TESTS=ON`. Build `trtmc`,
`trtmc_backend_trt`, `trtmc_model_granite4_vision`, `granite4_vision_e2e`,
`granite4_vision_tokenizer`, and `granite4_vision_preprocess`. Set
`TRTMC_RUNTIME_ROOT` to the directory containing the runtime libraries and
CLI. If the test helpers or CLI live elsewhere, set `TRTMC_NATIVE_BUILD_DIR`
or `TRTMC_BINARY` respectively. Then run:

```sh
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/granite4_vision/tests --e2e-model granite4_vision -q
```

The selected checkpoint test checks every loaded parameter, native preprocessing
and tokenization against Transformers, all eight routes with small deterministic
models, generated tokens and text on real and synthetic images, repeated
requests, rejected requests and CLI behavior. The FP32 case must reproduce the
Transformers FP32 tokens exactly; the BF16 and FP8 cases must give the same answer through
every native entry point and stay within a teacher-forced KL and top-1 bound
against Transformers FP32 (`tests/thresholds`). The JPEG fixture is a family-local copy of the repository image
used by the existing CLIP tests.

The standard benchmark uses a lossless copy of the original generated checkerboard and its existing question.

## Precision

TensorRT 11.5, one request with one image (vision engine once, then one text-engine call per token, each over the
512-token profile); quality on 32 held-out photos with one question each, teacher-forced along the Transformers FP32
answer (32 tokens), against Transformers FP32:

| Build | GPU | Vision ms | Text ms per token | 32-token request ms | Text plan GiB | KL | Top-1 |
|---|---|---|---|---|---|---|---|
| FP32 | B200 | 29.5 | 74.2 | 2405 | 12.7 | 2.8e-7 | 100% |
| BF16 (default) | B200 | 6.5 | 10.0 | 326 | 6.8 | 1.1e-4 | 99.5% |
| FP32 | B300 | 27.8 | 68.1 | 2206 | 12.7 | 2.8e-7 | 100% |
| BF16 (default) | B300 | 6.2 | 9.2 | 301 | 6.8 | 1.1e-4 | 99.7% |

BF16 is 7.4x faster on B200 and 7.3x on B300; it keeps the FP32 exponent range, so no projection input or output
can overflow, and no logit was non-finite.

## Quantization

No FP8 checkpoint is published, so `--quantization fp8` quantizes the BF16 checkpoint while the engine is built
(`quantization.py`). Recipe: W8A8 FP8 with per-tensor scales on the q, k, v, o, gate, up and down projections of
the 40 decoder layers. The SigLIP tower, the Q-Former projectors, the embeddings, the norms and the language-model
head stay unquantized. Static activation scales come from ModelOpt `FP8_DEFAULT_CFG` (max) on 128 photos with
32 generated tokens each (`calibrate_scales.py`, developer only) and are stored in `fp8_activation_scales.json`.
The inputs of `layers.6.mlp.down_proj` and `layers.39.mlp.down_proj` are more than 20 times the median of their
kind, so those two stay BF16 (278 of 280 projections quantized). The file stores the first final-norm values of
this checkpoint, and other checkpoints are refused.

Same measurement as Precision:

| Build | GPU | Text ms per token | 32-token request ms | Text plan GiB | KL | Top-1 |
|---|---|---|---|---|---|---|
| BF16 (default) | B200 | 9.98 | 326 | 6.8 | 1.1e-4 | 99.5% |
| FP8 | B200 | 8.31 | 272 | 3.9 | 0.0094 | 96.1% |
| BF16 (default) | B300 | 9.20 | 301 | 6.8 | 1.1e-4 | 99.7% |
| FP8 | B300 | 8.10 | 265 | 3.9 | 0.0094 | 96.1% |

FP8 makes the 32-token request 1.20x faster on B200 and 1.13x on B300; no logit was non-finite.

NVFP4 is not offered. NVFP4 gate, up and down projections (q, k, v and o in FP8) give KL 0.069 (top-1 89.5%), 7.3
times the FP8 loss, and only 1.07x (B200) and 1.05x (B300) the FP8 speed; NVFP4 on every projection gives KL 0.096.
