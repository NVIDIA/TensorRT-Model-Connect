# SANA-Video 2B 480p

The `sana_video` family implements the `text_to_video` task for
[Efficient-Large-Model/SANA-Video_2B_480p_diffusers](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p_diffusers).
The bundle uses a BF16 denoiser by default and a Wan 2.1 decoder with a BF16
Gemma 2 text encoder. `--precision fp32` builds the previous FP32 denoiser.
In BF16, the normalization statistics, the modulation and the linear-attention
sums stay in FP32. It uses the checkpoint's flow DPM-Solver++ midpoint schedule.

The default geometry is 832 by 480 with 81 frames. Choose a width and height
divisible by 16 within the 480p pixel budget, and a frame count of the form
`4k+1` from 1 through 121, when building the bundle.

Pass a prompt to the public C++ `TextToVideo` Task. The optional
`initial_latents` input is contiguous FP32 in NCTHW order, with 16 channels,
`(frames - 1) / 4 + 1` latent frames, and height and width reduced by 8.
Runtime configuration accepts `num_steps` (1–132), `guidance_scale`, `negative_prompt`,
`seed`, and `fps`. A provided latent tensor takes precedence over the seed.

Measured with TensorRT 11.5 (832x480, 81 frames, 50 steps, guidance 6; GPU
request = 2 text-encoder passes, 100 denoiser calls and the decoder):

| GPU | Denoiser call FP32 / BF16 | GPU request FP32 / BF16 | Denoiser plan FP32 / BF16 |
|---|---|---|---|
| B200 | 2459 / 267 ms | 252.0 / 32.9 s (7.7x) | 7862 / 4009 MiB |
| B300 | 2329 / 253 ms | 238.8 / 31.3 s (7.6x) | 7862 / 4009 MiB |

On 6 held-out prompts (25 steps), the mean LPIPS (AlexNet, every fourth frame)
to the Diffusers pipeline with an FP32 denoiser is 0.062 for FP32 and 0.126 for
BF16 (Diffusers BF16 denoiser: 0.138).

## FP8

No FP8 or NVFP4 checkpoint of SANA-Video is published, so `--quantization fp8`
(with the default BF16 precision) quantizes the original checkpoint while the
denoiser is built. The two dense 1x1 convolutions of the feed-forward
(`ff.conv_inverted`, `ff.conv_point`) of all 20 transformer blocks get
per-tensor FP8 weights with scale `amax / 448` and static per-tensor input
scales from `fp8_activation_scales.json`. The scales were calibrated once with
`calibrate_fp8_scales.py` (maximum input over 16 prompts at 832x480, 81
frames, all 50 steps and both guidance branches of the Diffusers pipeline).
FP8 weights are never stored. Attention, the text encoder and the decoder stay
as in the BF16 build. The default stays `--quantization none`.

Measured with TensorRT 11.5 (same request as above):

| GPU | Denoiser call BF16 / FP8 | GPU request BF16 / FP8 | Denoiser plan BF16 / FP8 |
|---|---|---|---|
| B200 | 266.7 / 250.5 ms (1.06x) | 32.9 / 31.2 s (1.05x) | 4009 / 3153 MiB |
| B300 | 253.4 / 233.7 ms (1.08x) | 31.3 / 29.3 s (1.07x) | 4009 / 3153 MiB |

On the 6 held-out prompts the mean LPIPS to the FP32 reference is 0.166
(BF16: 0.126, Diffusers BF16 denoiser: 0.138) and 0.084 to the BF16 engine; no
non-finite value. FP8 self-attention q, k, v projections as well are 1.10x but raise the
LPIPS to the BF16 engine to 0.112, so they stay BF16.

The E2E tests compare native frames to Diffusers using the same prompt file,
initial latents, guidance scale, and step count, for the FP32, BF16 and FP8
denoiser.
