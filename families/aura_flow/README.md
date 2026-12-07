# AuraFlow text-to-image

The AuraFlow family builds the UMT5 encoder, AuraFlow denoiser and AutoencoderKL decoder from the
[fal/AuraFlow-v0.3](https://huggingface.co/fal/AuraFlow-v0.3) Diffusers checkpoint. It uses strongly typed FP32
TensorRT plans and the `text_to_image` task. Image dimensions are fixed when the bundle is built and default to
768 × 768. The runtime accepts a prompt, an optional negative prompt, guidance scale, a step count, and either a seed
or an initial NCHW latent tensor. The runtime accepts up to 65,536 UTF-8 bytes per prompt.

The premerge case compares native PNG output with the Diffusers pipeline using the same prompts, scheduler settings
and initial noise. The checkpoint remains subject to the [Apache License 2.0](https://huggingface.co/fal/AuraFlow-v0.3/blob/2cd8588f04c886002be4571697d84654a50e3af3/LICENSE).
