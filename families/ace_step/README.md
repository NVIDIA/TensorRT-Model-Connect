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
