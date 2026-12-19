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
