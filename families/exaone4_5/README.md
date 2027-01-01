# EXAONE 4.5

This family builds the LG AI Research [EXAONE 4.5 33B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B)
vision-language model for the `images_text_to_text` Task. It uses the checkpoint
weights in BF16 and runs one sequence per GPU. The builder emits a vision plan
and one decoder plan shared by chunked prefill and greedy decode. Runtime
accepts user images and ordinary user, system, and assistant text. The bundle
supports up to 8,192 sequence positions and 4,096 vision patches per image.

The checkpoint is distributed separately under the
[EXAONE AI Model License Agreement 1.2 - NC](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B/blob/570aa4b15a4f45ba1133072b45f50198f6e3b4fd/LICENSE).

## Runtime prerequisites

The release wheel uses host ICU libraries compatible with the wheel build.
For a wheel built on Ubuntu 24.04, install the `libicu74` package on the host.
Source builds also require the ICU development package (`libicu-dev`).

## FP8 quantization

`--quantization fp8` builds the MLP projections (gate, up and down) of all 64
decoder layers as FP8 (e4m3) GEMMs; the default stays `--quantization none`
(BF16). The layer list follows the publisher's FP8 checkpoint
`LGAI-EXAONE/EXAONE-4.5-33B-FP8`, which keeps attention projections, the vision
tower and `lm_head` unquantized. That checkpoint uses per-channel weight scales
with dynamic per-token activations, which TensorRT cannot run as FP8 GEMMs, so
the family quantizes the BF16 checkpoint itself:

- Weights: one per-tensor scale `amax / 448` per projection, computed while the
  engine is built.
- Activations: static per-tensor scales `amax / 448` of the gate/up input and of
  the down input of each layer. The maxima are measured during the build: the
  BF16 text decoder runs layer by layer in PyTorch over the fixed chat prompts in
  `calibration.py` (about one minute on B200 or B300, one layer on the GPU at a
  time). No scale file is stored.
- Image rows: the calibration prompts are text only, and in the first layers the
  MLP inputs at image rows are larger than at text rows (up to 4.7x at the
  gate/up input and 24x at the down input in layers 0 to 11, at most 2x after).
  Layers 0 to 11 therefore use `8 * amax / 448`. Without this a one-word OCR
  answer changed on B300.

FP8 builds need PyTorch with CUDA. Attention, norms, the vision plan,
embedding and `lm_head` are the same as in the BF16 build.

Measured with TensorRT 11.5.0.63, batch 1, 8,192-position bundle, engine driven
like the native runtime (64-row prefill chunks, one-row decode):

| GPU | Build | Decoder plan | 512-token prefill | Decode step | Decode step at 4,096 rows | 512 + 128 token request |
|---|---|---|---|---|---|---|
| B200 | BF16 | 60.6 GiB | 141.3 ms | 19.0 ms | 29.9 ms | 2,572 ms |
| B200 | FP8 | 35.5 GiB | 97.6 ms (1.45x) | 14.2 ms (1.33x) | 25.2 ms (1.19x) | 1,919 ms (1.34x) |
| B300 | BF16 | 60.6 GiB | 120.5 ms | 16.3 ms | 26.4 ms | 2,203 ms |
| B300 | FP8 | 35.5 GiB | 90.1 ms (1.34x) | 14.4 ms (1.13x) | 24.6 ms (1.07x) | 1,931 ms (1.14x) |

Quality against Transformers 5.14.1 BF16, teacher-forced over 5,120 answer
tokens of 40 held-out chat samples (code, math, science, chat):

| GPU | Build | KL mean | Top-1 agreement | Perplexity (Transformers: 2.159 / 2.156) |
|---|---|---|---|---|
| B200 | BF16 | 0.0025 | 96.4% | 2.154 |
| B200 | FP8 | 0.0041 | 95.8% | 2.155 |
| B300 | BF16 | 0.0025 | 97.0% | 2.154 |
| B300 | FP8 | 0.0042 | 96.5% | 2.152 |

No non-finite logits. The FP8 OCR test cases give the same tokens as
Transformers BF16. The FP8 manifest also has a teacher-forced case: the engine
is fed the Transformers BF16 greedy answers (48 tokens) to four text prompts and
must reach a mean KL of at most 0.008 and a top-1 agreement of at least 95%
(measured: KL 0.0031 on B200 and B300, top-1 97.9% and 99.0%). With all
activation scales multiplied by 0.3 the KL is 0.018, and with 0.1 the top-1
agreement is 81% to 83%, so the case fails; the short OCR answers alone do not
detect such builds.

Not offered (measured with `amax / 448` in all layers): quantizing the attention
projections as well is 7% to 8% faster at decode at a similar loss (KL 0.0049
to 0.0054) but is not in the publisher's layer list. NVFP4 (B300): NVFP4
gate/up with FP8 down and attention is 1.23x faster at decode than this FP8
build but has 3.7x its KL (0.0156); NVFP4 on all three MLP projections with FP8
attention has 5.3x (0.0221).
