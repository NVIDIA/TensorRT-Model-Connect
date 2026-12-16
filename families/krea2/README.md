# Krea 2 Turbo

The distilled `Krea2Pipeline` checkpoint produces a 1024 × 1024 RGB image
through `text_to_image`. The BF16 bundle holds the tapped Qwen3-VL prompt
encoder, the Krea velocity network, and the Qwen image decoder. The native
runtime handles the padded chat template, flow-matching Euler schedule,
latent layout, and image output.

The pinned E2E test shares the initial latent tensor between Diffusers and the
native CLI. Both paths encode the instruction, perform eight denoising steps,
and decode the resulting image. The test records both images, numeric
comparisons, seed, and input latents.

Source builds for Krea 2 require the ICU development libraries for `uc` and
`i18n` (`libicu-dev` on Ubuntu). Exporting the VAE attention requires PyTorch
2.8 or newer.
