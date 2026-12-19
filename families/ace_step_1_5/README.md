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
