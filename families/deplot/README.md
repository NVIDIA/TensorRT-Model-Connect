# Deplot

This family builds `google/deplot` revision
`6e76d62430da16986be3426bae32301fb9115397` for chart-to-table generation
through the public `images_text_to_text` v1.0 Task. Rebuild older
`vision_language_generation` bundles. Each call takes a single user message with
one chart image and one text part. The text may be empty.

The supported question is the published instruction:
`Generate underlying data table of the figure below:`. An empty prompt selects
that instruction. The builder renders its header once with the upstream Arial
font at revision `7f29c3755a0de4c552c4b474cef01d10eb3d5e8b` of
`ybelkada/fonts`. The bundle contains the rendered RGB pixels; the font stays
in the ordinary Hugging Face asset cache.

The native runtime owns header composition, Pillow-compatible bicubic byte
resizing, per-image normalization, floating bilinear antialiasing, and the
2048-patch grid. The encoder and cached decoder plans own Pix2Struct math,
including row/column embeddings, unscaled attention, RMS normalization,
gated tanh GELU, and decoder relative-position buckets. All GPU math uses
TensorRT. Input pixels are interleaved RGB floats in `[0, 1]`.

Each call returns generated text and token IDs, including a generated EOS.
The omitted token limit is the smaller of 128 and decoder capacity. A positive
`max_new_tokens` overrides that limit and `eos_token_id` overrides the stop token.

The selected profile uses bf16 (the default) or FP32, batch size one, tensor
parallel size one, 2048 patches, and a 256-token decoder capacity, with
optional FP8 quantization (see below). Alternate questions are outside this
profile. Install `requirements.txt` and
`tests/requirements.txt`, build `trtmc`, `trtmc_model_deplot`, `test_deplot_sdk_cpp`, and
`deplot_preprocess`, and set `TRTMC_RUNTIME_ROOT` to that native build directory.
The test uses the `trtmc` executable in that build directory by default. Set
`TRTMC_BINARY` to the executable path when using a separate CLI installation.
Set `TRTMC_DEPLOT_MODEL_DIR` to the pinned local checkpoint. Cache the pinned
font before an offline build.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/deplot/tests --e2e-model deplot -q
```

Tests compare all small-model encoder values, decoder logits, and cache states
against Transformers 5.3.0 at `5e-5` absolute and relative tolerance. Every
real-image patch value must match upstream preprocessing within `2e-5`.
The benchmark asset `tests/data/sales.png` is the first repository-generated
sales chart produced by the existing `_charts` test fixture.
Two procedural charts must retain their data values. The FP32 bundle must
produce exactly the upstream greedy token IDs and text; the bf16 bundle must
choose every token within 1.0 logit of the largest FP32 Transformers logit given
its own earlier tokens (the FP8 bundle within 3.0 logit), and keep the first
value of every chart row. Repeat requests, the empty-prompt default, and
rejection recovery use the same loaded native Task. Pillow 13.0.0 pins header
rendering and byte-resize behavior.

## Precision

bf16 is the default. The bf16 engines run the projections, the attention and the
gated GELU of the encoder and decoder in bf16; the patch, row, column and token
embeddings, the residual stream, the RMS-norm statistics, the attention masks
with the relative position bias, and the engine inputs and outputs (including
both caches) stay FP32. `--precision fp32` keeps the previous FP32 engines.

Measured with TensorRT 11.5 on 96 ChartQA test charts (10,192 tokens). Each
token is scored against Transformers FP32 given the same earlier tokens:

| Build | Bundle (MiB) | KL mean | Top-1 | Same output |
|---|---|---|---|---|
| FP32 | 1,084 | 0 | 100% | 100% |
| bf16 | 635 | 0.00003 | 99.95% | 94.8% |

| GPU time (ms) | Encoder | Decoder step | 128-token request |
|---|---|---|---|
| B200 FP32 | 14.3 | 1.51 | 207 |
| B200 bf16 | 1.40 | 1.05 | 136 |
| B300 FP32 | 13.8 | 1.41 | 194 |
| B300 bf16 | 1.24 | 0.95 | 123 |

A native request takes about 7 ms per generated token in both builds, because
the runtime copies the decoder caches between host and device at every step
(92-token chart on B200: FP32 720 ms, bf16 694 ms).

## FP8 quantization

`--quantization fp8` (with the default bf16 precision) quantizes the 216
encoder and decoder projections listed in `quantization.py`: FP8 weights with
one scale per tensor, and static input scales calibrated once on 160 ChartQA
validation charts and stored in `fp8_activation_scales.json`. The inputs of
encoder `mlp.wo` in layers 9 and 11 are more than 20 times the median and stay
bf16. FP8 needs bf16 precision.

Measured with TensorRT 11.5 on the same 96 charts, against Transformers FP32
(B200 and B300 give the same quality numbers):

| Build | Bundle (MiB) | KL mean | KL p99 | Top-1 | Same output | First 3 rows same |
|---|---|---|---|---|---|---|
| bf16 | 635 | 0.00003 | 0.0009 | 99.95% | 94.8% | 95.8% |
| FP8 | 453 | 0.0023 | 0.057 | 99.60% | 79.2% | 87.5% |

| Time (ms) | Encoder | Decoder step | 128-token request (GPU) | 92-token native request |
|---|---|---|---|---|
| B200 bf16 | 1.40 | 1.05 | 136 | 694 |
| B200 FP8 | 1.29 | 0.99 | 128 | 657 |
| B300 bf16 | 1.24 | 0.95 | 123 | 946 |
| B300 FP8 | 1.21 | 1.07 | 138 | 946 |

FP8 only in the encoder (decoder bf16) halves the loss (KL 0.00075, 89.6% same
output) but keeps more of the bundle in bf16.
