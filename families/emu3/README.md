# Emu3 image-conditioned chat

This family owns `BAAI/Emu3-Chat-hf` at revision
`414c0a163edad789827ee473a71b75c7de546347`. It implements the
`images_text_to_text` Task using TensorRT engines for the image VQ encoder
(FP32) and the causal language decoder (bf16 by default, FP32 with
`--precision fp32`).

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
video, distributed execution, quantization other than FP8 and profile overrides
are rejected. See Precision and Quantization below.

```bash
python -m tensorrt_model_connect build /path/to/Emu3-Chat-hf -o emu3.bundle --family emu3 \
  --task images_text_to_text --precision bf16 \
  --max-sequence-length 4480 --image-height 512 --image-width 512
trtmc run emu3.bundle --image image.png --prompt 'Describe this image.' \
  --max-new-tokens 8 --runtime-root /path/to/runtime
```

Tests compare native prompt tokens, Unicode decoding and image normalization to
the published processor; small spatial, temporal, VQ and decoder stages to the
original model; every full-checkpoint image code to the reference; and native
Task and CLI generated tokens and text exactly for the FP32 bundle. The bf16
case (`manifests/emu3-chat-hf-bf16.json`) keeps the exact image codes and instead
requires every native token to be within 1.0 of the FP32 model's largest logit
given the bundle's own earlier tokens and a teacher-forced KL divergence below
0.002 on the FP32 greedy tokens. The FP8 case
(`manifests/emu3-chat-hf-fp8.json`) uses the same checks with bounds 0.5 and
0.006 (see Quantization). Repeated requests and recovery after invalid
requests exercise the native lifecycle.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/emu3/tests --e2e-model emu3 -q
```

The benchmark fixture `tests/data/checker.png` reproduces the synthetic checkerboard from the existing checkpoint test.

## Precision

The default build runs the causal text decoder in bf16. The RMS statistics, the
language-model head (one row) and every engine input and output stay FP32, and
the image VQ encoder stays FP32 so its nearest-code search keeps the published
image codes; the runtime and `runtime.json` are the same for both precisions.
The bf16 decoder uses the TensorRT attention layer with its causal mask:
TensorRT 11.5 cannot build the explicit FP32-masked Softmax over 1024 or more
bf16 rows. The FP32 build (`--precision fp32`) keeps the explicit FP32
attention. The text engine has no KV cache: every generated token runs all 4480
rows.

TensorRT 11.5, 4480-token profile, GPU time; a request is the vision engine
plus 8 text steps:

| GPU | Text step FP32 / bf16 | Request FP32 / bf16 | Text plan FP32 / bf16 |
|---|---|---|---|
| B200 | 1606 / 59.1 ms (27.2x) | 12.91 / 0.536 s (24.1x) | 31.7 / 17.2 GiB |
| B300 | 1306 / 53.6 ms (24.4x) | 10.51 / 0.489 s (21.5x) | 31.7 / 17.2 GiB |

The FP32 vision engine takes 63.0 ms (B200) / 60.7 ms (B300) in both builds.
Against the FP32 Transformers model on 24 held-out COCO image requests (up to 24
greedy tokens each, teacher forced, 415 positions), the bf16 build has a mean
KL divergence of 1.6e-4 (B200) / 1.5e-4 (B300) and 99.5% / 99.3% top-1
agreement; the first 16 free-running greedy tokens equal the FP32 model's in
23 / 24 (B200) and 22 / 24 (B300) requests; no logit is non-finite. In the bf16
E2E case the largest greedy logit gap is 0.003 and the teacher-forced KL
3.5e-5 (B200) / 3.0e-5 (B300).

## Quantization

```bash
python -m tensorrt_model_connect build /path/to/Emu3-Chat-hf -o emu3-fp8.bundle --family emu3 \
  --task images_text_to_text --precision bf16 --quantization fp8 \
  --max-sequence-length 4480 --image-height 512 --image-width 512
```

No FP8 or NVFP4 checkpoint of Emu3-Chat exists, so `--quantization fp8`
quantizes the original checkpoint while it builds the text engine
(`quantization.py`); FP8 weights are never stored. The default stays `none`.
The recipe follows the VLM guidelines of ModelOpt (language model only, static
per-tensor scales, max calibration), narrowed by measurement:

| Part | Precision |
|---|---|
| gate, up and down projections of the 32 text decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| q, k and v projections (FP8 there gave KL 0.0093 instead of 0.0052 for about 7% of the text step) | bf16 |
| attention output projection (TensorRT 11.5 cannot build an FP8 Quantize after its attention layer) | bf16 |
| VQ image encoder, token embedding, language-model head, norms | as in the bf16 build |

The input scales in `fp8_activation_scales.json` are the largest absolute
projection inputs (the ModelOpt `FP8_DEFAULT_CFG` max statistic) over 256 COCO
images with questions and teacher-forced answer text, each cut to the 4480-token
profile, divided by 448 (`calibrate_scales.py`, a developer tool). No input is
more than 20 times the median of its kind, so every MLP projection is quantized.
Another checkpoint or model config raises and asks for calibration. The
Dequantize writes bf16 like the unquantized GEMMs.

TensorRT 11.5, 4480-token profile, GPU time (a request is the vision engine plus
8 text steps):

| GPU | Text step bf16 / FP8 | Request bf16 / FP8 | Text plan bf16 / FP8 |
|---|---|---|---|
| B200 | 59.1 / 40.4 ms (1.46x) | 536 / 386 ms (1.39x) | 17.2 / 12.0 GiB |
| B300 | 53.6 / 36.5 ms (1.47x) | 489 / 352 ms (1.39x) | 17.2 / 12.0 GiB |

On the 24 held-out requests above, the FP8 build has a mean KL divergence of
0.0052 (B200 and B300) from the FP32 Transformers model (bf16: 1.6e-4 /
1.5e-4) and 96.6% top-1 agreement (bf16: 99.5% / 99.3%); the first 16
free-running greedy tokens equal the FP32 model's in 18 / 24 (B200) and 16 / 24
(B300) requests; no logit is non-finite. The plan has 96 (B200) / 128 (B300)
FP8 layers. In the FP8 E2E case the largest greedy logit gap is
0.003 (B200) / 0.042 (B300) and the teacher-forced KL 0.0012 / 0.0015;
activation scales times 0.3 (gap 0.53 to 0.73, KL 0.015) and 0.1 (gap 2.1 to
3.2, KL 0.42) fail it.

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) was
measured and is not offered: with the gate, up and down projections in NVFP4 and
q, k and v in FP8, the text step is 30.3 ms (B200) / 29.9 ms (B300), 1.22x
faster than the same layout in FP8 (37.0 ms, B200; text plan 8.9 GiB), but the
KL divergence is 0.062 (6.6x that layout's 0.0093, 12x the FP8 recipe above) and
top-1 agreement 88.9%.
