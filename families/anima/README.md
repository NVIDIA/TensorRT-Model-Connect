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
