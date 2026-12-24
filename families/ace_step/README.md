# ACE-Step v1.5 XL Turbo

This family builds `ACE-Music/acestep-v15-xl-turbo-diffusers` at native BF16
for TensorRT. It implements the public `text_to_audio` task for one music
caption per request on one GPU. The output is 30 seconds of interleaved,
48 kHz stereo PCM.

The bundle contains the caption, empty-lyrics and silence-timbre conditioner,
a DiT Euler step, and the Oobleck waveform decoder. The runtime applies the
eight-step Turbo schedule with shift 3. Set the request's nonnegative integer
`seed` to control the initial Gaussian latent. Caption formatting and
tokenization must fit the 256-token text profile, including the template.
Caption-to-music uses the checkpoint's no-source-audio path.

```sh
python -m tensorrt_model_connect build \
  ACE-Music/acestep-v15-xl-turbo-diffusers \
  --revision 200ba991ae448051e14b0183157e35c2d27c9fb0 \
  --output acestep-xl-turbo.bundle
trtmc generate-audio acestep-xl-turbo.bundle \
  --prompt "An instrumental jazz trio with piano and brushed drums" \
  --set seed=42 --output trio.wav
```

The family tests compare stereo output with the official Diffusers pipeline
using the same checkpoint, prompt and initial latent.

## Precision and speed

The conditioner and the DiT run in BF16. RMSNorm, attention scores and softmax,
and SiLU stay FP32. The FP32 attention matmuls of the DiT use TF32 (the
conditioner keeps them strict FP32). The Oobleck decoder runs in FP32 with TF32
convolutions.

One 30-second request at batch 1 with TensorRT 11.5 (GPU time of the
conditioner, eight DiT steps, and the decoder):

| GPU | DiT step, attention strict FP32 / TF32 | Decoder strict FP32 / TF32 | Request before / now | Speedup |
|---|---|---|---|---|
| B200 | 10.31 / 8.45 ms | 83.0 / 17.2 ms | 169.4 / 88.7 ms | 1.91x |
| B300 | 9.73 / 8.00 ms | 80.4 / 16.5 ms | 161.6 / 84.1 ms | 1.92x |

The TF32 decoder output stays within waveform cosine 0.9999997 of the strict
FP32 decoder for the same latents. On 16 held-out captions the cosine of the
final latents to the Diffusers reference is 0.964 (B200) and 0.965 (B300),
against 0.964 and 0.961 with strict FP32 attention.

## Quantization

`--quantization fp8` (default `none`) quantizes the 84 MLP projections
(`gate_proj`, `up_proj`, `down_proj`) of DiT layers 2 to 29 while the engine is
built: per-tensor FP8 weights with scale `amax / 448`, and static per-tensor
input scales from `fp8_activation_scales.json`. The scales were calibrated once
with `calibrate_fp8_scales.py` (maximum input over 32 captions and all eight
Turbo steps of the Diffusers pipeline). FP8 weights are never stored. The first
and last two DiT layers, the attention projections, the conditioner, the
embedders, the output projection, and the decoder stay as in the BF16 build.

Measured with TensorRT 11.5 on 16 held-out captions:

| GPU | DiT step BF16 / FP8 | Request BF16 / FP8 | DiT plan BF16 / FP8 | Final-latent cosine to the Diffusers reference BF16 / FP8 | Final-latent cosine FP8 to BF16 |
|---|---|---|---|---|---|
| B200 | 8.45 / 7.87 ms (1.07x) | 88.7 / 84.1 ms (1.05x) | 7960 / 5965 MiB | 0.964 / 0.965 | 0.979 |
| B300 | 8.00 / 7.33 ms (1.09x) | 84.1 / 78.7 ms (1.07x) | 7959 / 5968 MiB | 0.965 / 0.965 | 0.970 |

The DiT has 375 tokens per step, so its GEMMs are small and FP8 mainly saves
weight memory. FP8 in all 32 layers is at most 2% faster than this recipe but
stays further from the BF16 build: final-latent cosine 0.966 to 0.972 against
0.970 to 0.980 over four measurements (two GPUs, with strict FP32 and with TF32
attention). FP8 attention projections as well (q, k, v, and o of self- and
cross-attention) made the step about 5% faster than FP8 in the MLP alone but
lowered that cosine to 0.93 to 0.94 (measured with strict FP32 attention), so
they stay BF16.

NVFP4 (measured, not offered): the best NVFP4 recipe (`gate_proj` and
`up_proj` in NVFP4, `down_proj` in FP8, all layers) makes the DiT step 1.05x
(B200) and 1.02x (B300) faster than the FP8 build, but its loss against the
BF16 build is 3.7x (B200) and 2.7x (B300) the FP8 loss (final-latent cosine
0.923 / 0.919, waveform cosine 0.80 / 0.80). NVFP4 for all three MLP
projections or without the edge layers was not better.
