# GLM-OCR

This family runs `zai-org/GLM-OCR` (`model_type: glm_ocr`, `GlmOcrForConditionalGeneration`)
on the `images_text_to_text` Task: one or more page images plus a text prompt in, the
recognized text out. The E2E cases pin revision `2e85a62840ccac27daa451df36c736c4636b8628`.

| Checkpoint | Inputs | Output | Execution |
| --- | --- | --- | --- |
| `zai-org/GLM-OCR` | Image(s) and text, optionally after system and earlier turns | Text | Autoregressive, greedy |

The family runs the complete model: the 24-block vision tower with its 2x2 downsample and
patch merger, the multimodal rotary positions, and the 16-layer GLM decoder. The
checkpoint's multi-token-prediction layer (decoder layer 16) is not on the generation path
and is not built. Video input, sampling, batching, tensor parallelism and quantized builds
are not offered.

## Build

```sh
python -m tensorrt_model_connect build /path/to/GLM-OCR \
  --family glm_ocr --task images_text_to_text --precision bf16 -o glm-ocr.bundle
```

`bf16` (the default) keeps the checkpoint's BF16 weights; `fp32` builds the same graphs in
FP32 with TF32 disabled. `--quantization fp8` (with `bf16`) runs the decoder projections in
FP8; see Quantization. A bundle holds three engines (vision, decoder prefill, one-token
decoder), the BF16 token-embedding table, the checkpoint's `tokenizer.json` and
`runtime.json`.

* `--max-sequence-length` sets the key/value cache: prompt (including image tokens) plus
  generated tokens. Default 16384.
* `--image-height` / `--image-width` (together) declare the largest input image, in pixels.
  The vision engine is sized for every image up to that size after the processor's resize,
  including the enlargement of small images. Default: the processor's own limit (9,633,792
  pixels over two frames, i.e. 24,576 vision patches). An image that needs more patches is
  refused with a message, never shrunk.

## Run

```sh
trtmc run glm-ocr.bundle --image page.png --prompt "Text Recognition:" --max-new-tokens 1024
```

The prompts the model card documents are `Text Recognition:`, `Formula Recognition:`,
`Table Recognition:` and JSON-schema information extraction. Generation is greedy. Task
options: `max_new_tokens` (without it generation stops at an end-of-sequence token or a
full cache), and `temperature`, `top_k`, `top_p` only with values that keep decoding greedy
(`top_k` 1, the default, or `temperature` 0), as the shared vision profile sends them;
sampling requests are refused. Template controls such as `enable_thinking` are not offered.

The native runtime reproduces the checkpoint's host-side processing: the chat template
(system, user and assistant messages; images in user messages), the tokenizer
(`tokenizer.json`'s byte-level BPE with its pre-tokenizer regex and added tokens), and
the torchvision `Glm46VImageProcessor`: `smart_resize`, PyTorch's antialiased bicubic
resize of 8-bit images, CLIP normalization and merge-window patch order. Images are RGB
(UInt8, or Float32 values on the 1/255 grid).

## Validation

`tests/test_e2e.py` builds each manifest's bundle, runs the CLI and runs the official
Transformers model on the same pixels:

* `fp32`: tokens and text identical to the official FP32 model.
* `bf16`: teacher-forced against the official FP32 model, each token within 2.0 logits of
  the FP32 maximum (the calibration is in the test).

Its host-parity tests compare the native preprocessing (bit-exact), tokenizer, pre-tokenizer
(every Unicode scalar and random text), prompt rendering and rotary positions with the
processor and the tokenizers library. They run the host probe of `test_glm_ocr_runtime`, the
family's CTest executable, which without arguments covers the same host steps without a
checkpoint (`tests/cpp/test_runtime.cpp`).

```sh
TRTMC_BINARY=<build>/trtmc TRTMC_RUNTIME_ROOT=<build> TRTMC_NATIVE_BUILD_DIR=<build> \
  python -m pytest families/glm_ocr/tests --e2e-model glm_ocr -v
```

## Quantization

`--quantization fp8` quantizes the BF16 checkpoint at build time (the default stays
`none`). No ModelOpt FP8 or NVFP4 checkpoint of GLM-OCR exists on the Hub (the public
quantized repositories are third-party FP8-dynamic and NVFP4 exports), and no official
quantization config exists.

| Choice | Decision |
|---|---|
| Quantized | `q_proj`, `k_proj`, `v_proj`, `mlp.gate_up_proj` (gate and up halves) and `mlp.down_proj` of the 16 decoder layers, in the prefill and decode engines |
| Kept BF16 | `o_proj` (TensorRT 11.4 cannot compile an FP8 Quantize right after the fused attention), embeddings, norms, the attention core, `lm_head`, the vision tower and merger (FP8 vision lowers the image-feature cosine from 0.995 to 0.957 and doubles the text error) |
| Graph | `activation -> Quantize -> Dequantize(bf16) -> MatMul`, weight `FP8 constant -> Dequantize(bf16)`, transposed MatMul |
| Weight scale | per tensor, amax / 448, at build time (gate and up each have their own) |
| Activation scale | static per tensor; ModelOpt `FP8_DEFAULT_CFG` (max) over 64 FUNSD training pages (`nielsr/funsd` at `7e7eeeedd84ce86540eb83cbbf7c75a3fcc7c7a5`), each teacher-forced over its prompt and its BF16 greedy transcription (`calibrate_fp8_scales.py`); no outlier (a scale above 20x the median of the same projection would stay BF16) |
| Scale file | `fp8_activation_scales.json`, keyed by the text config plus two weight sums; a missing or extra projection is an error |
| TensorRT 11.1 | the fused gate/up kernel with FP8 inputs does not compile; the build turns it off (`-peep:match_dual_gemm=off`) before TensorRT 11.4 |
| Checks | an already-quantized checkpoint, `fp32`, NVFP4 and other formats are refused |

Measured against the BF16 default (TensorRT 11.4.0.106; a page request is the E2E page
image, 2244 patches and a 573-row prompt, with 512 generated tokens: vision + prefill + 512
decode steps of GPU time, one decode call per token as the native runtime does; median of 5
interleaved rounds, both bundles built through the family `build()` in one job per GPU):

| GPU | TensorRT | Bundle MiB | Prefill ms | Decode ms/token | Request ms | vs BF16 |
|---|---|---|---|---|---|---|
| B200 | 11.4 | 3243.0 -> 2408.0 | 2.05 -> 1.96 | 1.331 -> 1.343 | 691.9 -> 694.8 | 0.996x |
| B300 | 11.4 | 3243.0 -> 2408.0 | 2.04 -> 1.68 | 1.281 -> 1.229 | 664.5 -> 633.9 | 1.048x |
| B300 | 11.1 | 3243.1 -> 2413.0 | 1.90 -> 1.73 | 1.267 -> 1.357 | 656.1 -> 701.2 | 0.936x |

The decoder plans shrink from 1116 to 699 MiB (prefill) and 1113 to 694 MiB (decode); the
bundle is 25.7% smaller.

Quality against the BF16 model in PyTorch (Transformers 5.17, `GlmOcrForConditionalGeneration`)
on 50 held-out FUNSD test pages with `Text Recognition:`: KL(reference || engine) and top-1
agreement teacher-forced along the reference's greedy output (17306 tokens); "text" is the
free-running greedy output of the engine on 20 of these pages against the reference text.

| GPU, TensorRT | Build | KL mean | KL p99 | Top-1 | Identical text | CER |
|---|---|---|---|---|---|---|
| B200, 11.4 | BF16 | 0.00023 | 0.0041 | 99.88% | 12 of 20 | 0.39% |
| B200, 11.4 | FP8 | 0.00111 | 0.0211 | 99.73% | 10 of 20 | 1.41% |
| B300, 11.4 | BF16 | 0.00021 | 0.0038 | 99.88% | 12 of 20 | 0.39% |
| B300, 11.4 | FP8 | 0.00103 | 0.0239 | 99.76% | 9 of 20 | 1.51% |
| B300, 11.1 | BF16 / FP8 | 0.00023 / 0.00099 | 0.0043 / 0.0218 | 99.89% / 99.73% | 12 / 10 of 20 | 0.64% / 1.58% |

The loss is real for an OCR model: the character error rate against the BF16 model goes from
0.4% to about 1.5%. The E2E line image gives the BF16 text; the page image differs from it in
0.13% of its characters. No non-finite logit in any teacher-forced or greedy step, on the two
E2E images, on a page resized to 2480x3508 (24180 patches), on a 1024x1024 noise image and on
a blank page.

The FP8 manifest (`tests/manifests/glm-ocr-fp8.json`) has three premerge cases: the line and
the page with `Text Recognition:` and the page with `Formula Recognition:`. They use the bf16
gate (each native token within 2.0 logits of the FP32 maximum, teacher-forced): the FP8 bundle's
worst deficit is 0 to 0.47 on B200 and B300. A build with input scales x0.1 fails at the line
(6.8 logits); a build with input scales x0.3 gives the FP8 tokens on the line and the page and
fails only on the Formula case (5.4 logits), which is why that case is there. Input scales x3
pass (0 to 1.2; e4m3 keeps large values, only resolution near zero is lost).

Variants measured before this change (TensorRT 11.4, earlier tree, same method), kept for the
record; "FP8 decoder" is the shipped recipe:

| GPU | Variant | Bundle MiB | Vision ms | Prefill ms | Decode ms/token | Request ms | vs BF16 |
|---|---|---|---|---|---|---|---|
| B200 | BF16 (default) | 3062 | 4.52 | 2.64 | 1.412 | 732.1 | 1.00x |
| B200 | FP8 decoder | 2227 | 4.51 | 1.98 | 1.429 | 739.8 | 0.99x |
| B200 | FP8 decoder MLP | 2418 | 4.41 | 2.34 | 1.442 | 745.8 | 0.98x |
| B200 | FP8 vision | 2696 | 3.95 | 2.33 | 1.402 | 725.6 | 1.01x |
| B200 | FP8 decoder + vision | 1861 | 4.04 | 1.94 | 1.420 | 732.8 | 1.00x |
| B200 | NVFP4 decoder MLP, FP8 q/k/v | 1946 | 4.55 | 1.68 | 1.380 | 714.3 | 1.02x |
| B200 | NVFP4 decoder and vision MLP, FP8 rest | 1464 | 3.97 | 1.78 | 1.375 | 711.8 | 1.03x |
| B300 | BF16 (default) | 3062 | 4.01 | 2.55 | 1.366 | 708.6 | 1.00x |
| B300 | FP8 decoder | 2227 | 4.12 | 1.99 | 1.301 | 673.7 | 1.05x |
| B300 | FP8 decoder MLP | 2418 | 4.14 | 2.12 | 1.304 | 674.4 | 1.05x |
| B300 | FP8 vision | 2696 | 3.67 | 2.24 | 1.359 | 704.5 | 1.01x |
| B300 | FP8 decoder + vision | 1861 | 3.67 | 1.84 | 1.275 | 660.2 | 1.07x |
| B300 | NVFP4 decoder MLP, FP8 q/k/v | 1943 | 3.98 | 1.96 | 1.417 | 731.3 | 0.97x |
| B300 | NVFP4 decoder and vision MLP, FP8 rest | 1457 | 3.60 | 1.86 | 1.411 | 728.9 | 0.97x |

Quality (B200 / B300):

| Variant | KL mean | KL p99 | Top-1 | Vision cos | Identical text | CER |
|---|---|---|---|---|---|---|
| BF16 engine | 0.00023 / 0.00021 | 0.0041 / 0.0038 | 0.9988 / 0.9988 | 0.995 / 0.995 | 12 / 12 of 20 | 0.39% / 0.39% |
| FP8 decoder | 0.00115 / 0.00107 | 0.023 / 0.022 | 0.9976 / 0.9975 | 0.995 / 0.995 | 10 / 8 | 1.71% / 1.65% |
| FP8 decoder MLP | 0.00083 / 0.00073 | 0.015 / 0.016 | 0.9977 / 0.9980 | 0.995 / 0.995 | 11 / 12 | 1.81% / 0.86% |
| FP8 vision | 0.00397 / 0.00395 | 0.082 / 0.082 | 0.9951 / 0.9950 | 0.957 / 0.957 | 5 / 4 | 1.21% / 1.64% |
| FP8 decoder + vision | 0.00480 / 0.00482 | 0.109 / 0.105 | 0.9946 / 0.9945 | 0.957 / 0.957 | 5 / 5 | 3.17% / 2.33% |
| NVFP4 decoder MLP, FP8 q/k/v | 0.00767 / 0.00763 | 0.162 / 0.158 | 0.9937 / 0.9942 | 0.995 / 0.995 | 5 / 3 | 6.57% / 6.18% |
| NVFP4 decoder and vision MLP, FP8 rest | 0.0404 / 0.0393 | 1.02 / 0.91 | 0.9820 / 0.9828 | 0.863 / 0.863 | 3 / 1 | 11.0% / 10.5% |

NVFP4 has 6.7x to 8.4x the FP8 KL and a CER of 6% to 11%; it is not offered. Why FP8 gives
little speed: a page request is about 99% decode, and one decode step (0.5B decoder) is bound
by kernel launches, not weight reads; running decode from a CUDA graph would give more.

## Third-party notices

`NOTICE` lists the adapted code: the antialiased bicubic resize in `runtime/image.cpp`
(PyTorch v2.9.1, BSD-3-Clause, derived from Pillow-SIMD, MIT-CMU License) and the
processor, prompt, position and tokenizer behaviors reproduced from Hugging Face
Transformers v5.22.2 and tokenizers (Apache-2.0). It is installed with this family,
next to `UNICODE_LICENSE.txt`.

## Unicode data

The pre-tokenizer's letter, number and white-space classes (`runtime/unicode_tables.h`)
are generated from the Unicode 16.0
[UnicodeData.txt](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt) (SHA-256
`ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f`), redistributed under the
Unicode License v3 in `UNICODE_LICENSE.txt`, which is installed with this family. They
match the tokenizers library's regex for every Unicode scalar (a host-parity test).
Regenerate with:

```sh
python families/glm_ocr/tools/generate_unicode_tables.py \
  UnicodeData.txt families/glm_ocr/runtime/unicode_tables.h
```
