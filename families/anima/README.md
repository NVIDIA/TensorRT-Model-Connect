# Anima

Builds `circlestone-labs/Anima-Base-v1.0-Diffusers` as a family-owned BF16
(default) or FP32 TensorRT image pipeline. The family owns Qwen3 text encoding,
native Qwen BPE and T5 Unigram tokenization, the Anima text conditioner, Cosmos
Predict2 denoising, flow-matching Euler updates, and the Qwen-Image VAE's
single-frame decode path.

The initial profile produces one 64×64 RGB image, with at most 64 tokens in each
text tokenizer and 1–8 denoising steps. Conditioning keeps the checkpoint's
512-position minimum. Classifier-free guidance defaults to four; values from
one through twenty are supported. Prompts and negative prompts use the published
text encoders directly. Overlong inputs fail explicitly.

```bash
python -m tensorrt_model_connect build CHECKPOINT -o anima.bundle \
  --family anima --task text_to_image --precision bf16 \
  --image-height 64 --image-width 64 --max-sequence-length 64
trtmc generate-image anima.bundle --prompt 'a red house in a green field' \
  --num-steps 4 --guidance-scale 4 --seed 417 --output image.png
pytest families/anima/tests --e2e-model anima
```

Rebuild legacy `image_generation` bundles for the `text_to_image` v1.0 Task.
C11 and C++17 callers may pass initial latents as a typed request input.

Native seeded generation produces reproducible Gaussian initial latents. Supply
1024 finite float32 values with `--initial-latents-raw` to replay the same latent
input across implementations. The layout is `[1,16,1,8,8]`. Validation uses this
explicit input to compare the unmodified published FP32 workflow with TensorRT.

## BF16 default

`--precision bf16` (the default) builds the Qwen3 text encoder, the text
conditioner and the Cosmos denoiser in BF16, the checkpoint's own type. RMS and
layer normalization and the sinusoidal timestep projection stay FP32 inside
these engines. The VAE decode (one small call per image) and the Euler update
stay FP32, and every engine keeps FP32 inputs and outputs, so the native runtime
is the same for both precisions. `--precision fp32` builds the previous FP32
engines.

Speed with TensorRT 11.5: GPU time of one engine call (median of 200, CUDA
events) and of one request with the default 4 steps and guidance (2 text
encoder and conditioner calls, 8 denoiser calls, 4 Euler updates, 1 VAE decode).

| GPU | Precision | Denoiser call | Request (4 steps) | Request (8 steps) | Bundle |
|---|---|---|---|---|---|
| B200 | FP32 | 12.04 ms | 108.0 ms | 204.3 ms | 10.2 GiB |
| B200 | BF16 | 3.04 ms | 29.8 ms (3.62x) | 54.2 ms (3.77x) | 5.2 GiB |
| B300 | FP32 | 10.99 ms | 99.1 ms | 187.0 ms | 10.2 GiB |
| B300 | BF16 | 3.01 ms | 29.4 ms (3.37x) | 53.5 ms (3.50x) | 5.2 GiB |

Quality on 12 held-out prompts (2, 4 and 8 steps, guidance 4, fixed initial
latents) against the Diffusers FP32 pipeline, next to the official Diffusers
pipeline loaded in BF16:

| Images | PSNR mean (min) | LPIPS mean (max) | Mean abs error |
|---|---|---|---|
| TensorRT FP32, B200 and B300 | 96.0 dB (73.2) | 0.0000 | 0.00002 |
| TensorRT BF16, B200 | 24.4 dB (13.9) | 0.052 (0.276) | 0.046 |
| TensorRT BF16, B300 | 23.9 dB (11.4) | 0.058 (0.192) | 0.053 |
| Diffusers BF16 | 22.8 dB (12.5) | 0.064 (0.218) | 0.055 |

At 64×64 and 2 to 8 steps, a small change in the denoiser input can move the
image noticeably. On average the BF16 engines are closer to FP32 than the
published BF16 Diffusers pipeline; single images can move about as far as that
pipeline's worst image. No value is non-finite. The FP32 E2E case
keeps its pixel bounds; the BF16 case bounds the mean absolute error and PSNR
against the same FP32 reference.

The manifest pins the checkpoint revision and reference Diffusers version.
Small-model tests compare every text, conditioner, denoiser, and VAE boundary,
as well as guidance, Euler updates, and latent denormalization. Full-checkpoint
tests cover prompt and negative-prompt changes, two step counts, repeated inputs,
invalid requests followed by recovery, seeded native repeatability, and CLI PNG
output. Image editing, video generation, quantization, parallel sharding, and
KV caching are outside this profile. Native builds require ICU and SentencePiece.

## FP8 quantization study (not shipped)

`--quantization` stays `none`. No FP8 or NVFP4 checkpoint of this model is
published, so FP8 was measured by quantizing the BF16 denoiser weights at build
time (one `amax / 448` scale per projection, FP8 W8A8 with BF16 Dequantize) on
the BF16 default build, with TensorRT 11.5. Activations used static per-tensor
scales (`max(abs(input)) / 448` over 24 calibration prompts that are not test
prompts, 4 and 8 steps, both guidance halves, Diffusers FP32 pipeline). Only
the denoiser was studied: it is about 80% of the BF16 request time.

Denoiser call time (median of 200, CUDA events) and quality on the 12 held-out
prompts of the BF16 section (LPIPS against the Diffusers FP32 pipeline):

| Projections in FP8 (all 28 blocks unless noted) | Call B200 | Call B300 | Denoiser plan | LPIPS mean B200 / B300 |
|---|---|---|---|---|
| none (BF16 default) | 3.04 ms | 3.01 ms | 3.65 GiB | 0.052 / 0.058 |
| self q/k/v, cross q/k/v, feed-forward | 2.71 ms (1.12x) | 2.71 ms (1.11x) | 2.23 GiB | 0.150 / - |
| self q/k/v, cross k/v, feed-forward | 2.76 ms (1.10x) | 2.62 ms (1.15x) | 2.34 GiB | 0.137 / 0.118 |
| same, blocks 0, 1, 26 and 27 left BF16 | 2.77 ms (1.10x) | 2.62 ms (1.15x) | 2.44 GiB | 0.140 / - |
| feed-forward only | 2.81 ms (1.08x) | 2.68 ms (1.12x) | 2.78 GiB | 0.132 / 0.137 |
| feed-forward up projection only | 2.95 ms (1.03x) | 2.87 ms (1.05x) | 3.21 GiB | 0.143 / - |
| self q/k/v and cross k/v only | 2.95 ms (1.03x) | 3.00 ms (1.00x) | 3.22 GiB | 0.085 / 0.087 |

The Diffusers BF16 pipeline is at LPIPS 0.064 from the FP32 pipeline. No output
was non-finite. The plan sizes match 8-bit weights, and the profile shows FP8
(e4m3) GEMMs. Quantizing the adaLN modulation projections as well made the
denoiser slower (2.98 ms on B300). Activation scales computed in the engine for
each call (`max(abs(input)) / 448`, no stored table) gave the same quality and a
0.57x slower denoiser (5.35 ms on B200).

Why not shipped: every recipe that is faster (feed-forward in FP8, up to 1.15x
per denoiser call, 1.08x to 1.12x per request) moves the images 2.0 to 2.9 times
further from the FP32 pipeline than the BF16 build (LPIPS 0.12 to 0.15 against
0.052 to 0.058), more than the official BF16 pipeline. The guided 2 to 8 step
trajectory at 64×64 amplifies the per-call FP8 error. The only recipe near the
BF16 quality (attention projections only) is not faster. NVFP4 was not measured
(it rounds more than FP8).
