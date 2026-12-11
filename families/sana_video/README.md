# SANA-Video 2B 480p

The `sana_video` family implements the `text_to_video` task for
[Efficient-Large-Model/SANA-Video_2B_480p_diffusers](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p_diffusers).
The bundle uses an FP32 denoiser and Wan 2.1 decoder with a BF16 Gemma 2 text
encoder. It uses the checkpoint's flow DPM-Solver++ midpoint schedule.

The default geometry is 832 by 480 with 81 frames. Choose a width and height
divisible by 16 within the 480p pixel budget, and a frame count of the form
`4k+1` from 1 through 121, when building the bundle.

Pass a prompt to the public C++ `TextToVideo` Task. The optional
`initial_latents` input is contiguous FP32 in NCTHW order, with 16 channels,
`(frames - 1) / 4 + 1` latent frames, and height and width reduced by 8.
Runtime configuration accepts `num_steps` (1–132), `guidance_scale`, `negative_prompt`,
`seed`, and `fps`. A provided latent tensor takes precedence over the seed.

The E2E test compares native frames to Diffusers using the same prompt file,
initial latents, guidance scale, and step count.
