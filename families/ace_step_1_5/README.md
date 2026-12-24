# ACE-Step 1.5

This family builds `ACE-Music/Ace-Step1.5` (`acestep-v15-turbo`,
`Qwen3-Embedding-0.6B`, and `vae`) at native BF16 for TensorRT. It implements
the public `text_to_audio` task for one music caption per request on one GPU.
The output is 30 seconds of interleaved, 48 kHz stereo PCM.

The bundle contains the caption, empty-lyrics and silence-timbre conditioner,
one 24-layer DiT Turbo Euler step, and the Oobleck stereo waveform decoder.
The runtime applies the eight-step Turbo schedule with shift 3. Set the
request's nonnegative integer `seed` to control the initial Gaussian latent.
Caption formatting and tokenization must fit the 256-token text profile,
including the template. Caption-to-music uses the checkpoint's no-source-audio
path (`silence_latent.pt`).

```sh
python -m tensorrt_model_connect build \
  ACE-Music/Ace-Step1.5 \
  --revision 19671f406d603126926c1b7e2adc169acbcade22 \
  --output acestep-1-5-turbo-bf16.bundle
trtmc generate-audio acestep-1-5-turbo-bf16.bundle \
  --prompt "Instrumental bebop trio with a walking upright bass, brushed drums, and a bright acoustic piano solo." \
  --set seed=42 --output trio.wav
```

The family tests compare stereo output with the checkpoint's upstream PyTorch
reference (`Qwen3Model`, `AceStepConditionGenerationModel`, and
`AutoencoderOobleck`) using the same checkpoint, prompt, and initial latent.
Building the `ace_step_1_5` native runtime (`-DTRTMC_BUILD_FAMILIES=ace_step_1_5`)
requires ICU development files (`ICU::uc`, such as `libicu-dev` on Debian/Ubuntu)
for Unicode normalization in the BPE tokenizer.

## Precision and speed

The DiT, the Qwen3 text encoder, and the lyric and timbre encoders run in BF16.
RMSNorm, attention scores and softmax, SiLU, the SwiGLU product, and the biased
projections stay FP32; the SwiGLU product is rounded once to BF16 before
`down_proj`, as in the BF16 PyTorch reference. The Oobleck decoder runs in FP32
with TF32 convolutions.

One 30-second request at batch 1 with TensorRT 11.5 (GPU time of the
conditioner, eight DiT steps, and the decoder):

| GPU | FP32 `down_proj`, strict FP32 decoder | Current build | Speedup |
|---|---|---|---|
| B200 | 170.9 ms | 64.2 ms | 2.66x |
| B300 | 164.4 ms | 59.9 ms | 2.74x |

The TF32 decoder output stays within waveform cosine 0.999998 of the strict
FP32 decoder. On 16 held-out captions the cosine of the final latents to the
PyTorch reference is 0.977 (B200) and 0.983 (B300), against 0.978 and 0.984
with the FP32 `down_proj`.

## Quantization

`--quantization fp8` (default `none`) quantizes the 72 MLP projections
(`gate_proj`, `up_proj`, `down_proj`) of the 24 DiT layers while the engine is
built: per-tensor FP8 weights with scale `amax / 448`, and static per-tensor
input scales from `fp8_activation_scales.json`. The scales were calibrated once
with `calibrate_fp8_scales.py` (maximum input over 32 captions and all eight
Turbo steps of the PyTorch reference). FP8 weights are never stored. The
attention projections, the conditioner, the embedders, the output projection,
and the decoder stay as in the BF16 build.

Measured with TensorRT 11.5 on 16 held-out captions:

| GPU | DiT step BF16 / FP8 | Request BF16 / FP8 | DiT plan BF16 / FP8 | Final-latent cosine to PyTorch BF16 / FP8 |
|---|---|---|---|---|
| B200 | 5.39 / 5.04 ms (1.07x) | 64.1 / 61.4 ms (1.04x) | 3135 / 2272 MiB | 0.977 / 0.969 |
| B300 | 4.99 / 4.86 ms (1.03x) | 59.9 / 58.8 ms (1.02x) | 3134 / 2273 MiB | 0.983 / 0.971 |

The DiT has 375 tokens per step, so its GEMMs are small and FP8 mainly saves
weight memory. FP8 attention projections as well (q, k, v, o of self- and
cross-attention) make the step only about 3% faster than the MLP recipe and
lower the latent cosine to 0.950, so they stay BF16.
