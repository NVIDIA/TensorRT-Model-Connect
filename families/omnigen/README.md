# OmniGen v1 image editing

This family runs [Shitao/OmniGen-v1-diffusers](https://huggingface.co/Shitao/OmniGen-v1-diffusers)
through the `images_text_to_image_edit` Task. The denoiser uses BF16 TensorRT
and the VAE runs in its stored FP32 precision.

Build a single-device bundle for the input and output dimensions. Both sides
must be divisible by 16 and within 256–1024 pixels. The default is 512×512.
Provide one contiguous RGB image with that exact size and an editing
instruction. Include one inline `<img><|image_1|></img>` tag to place the
source in the prompt. When the tag is absent the family prepends it.
The instruction and the negative prompt each have a budget of 256 text
tokens including the dialogue framing.

The runtime exposes `num_steps`, `guidance_scale`, `image_guidance_scale`,
`negative_prompt`, and `seed`. When supplied, `initial_latents` contains
contiguous FP32 noise in `[1, 4, H/8, W/8]` layout. The seed controls the two
source VAE posterior samples and generates the initial noise when replay is
omitted.
