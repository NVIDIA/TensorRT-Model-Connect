# VisualCloze

This family owns `VisualCloze/VisualClozePipeline-384` at revision
`59c469d2772d927ffe55f3543c4d3bd556fd46a4`. It builds the complete FP32
generation pipeline with CLIP, T5, the VAE encoder, the fill transformer, and
the VAE decoder. The Task is `images_text_to_image_edit`.

Pass three contiguous uint8 RGB images, each 384×384, in this order: example
source, example target, query source. They form a two-row, two-column grid
whose last cell is missing. `task_prompt` describes the example transformation;
the request prompt describes the missing image. The output is that 384×384 RGB
image, as owned float pixels in [0,1]. Prompt strings support printable ASCII
and whitespace; tokenizer control spellings are rejected.

Runtime configuration accepts `task_prompt` (required, nonempty), `num_steps`
(1–1000, default 30), `guidance_scale` (nonnegative, default 30), and `seed`
(uint32, default zero). Distilled guidance is passed to the transformer.
A continuous SplitMix64/Box–Muller stream supplies both sampled row posteriors
and the packed initial noise. Initial-latent replay is unsupported and rejected.
The optional second upsampling/SDEdit pass, other grid shapes, image sizes,
batching, parallelism, and other precisions are unsupported.

The two fixed tests compare native SDK pixels with the original Diffusers
generation pipeline, including posterior sampling, initial noise, the complete
flow schedule, and query cropping. Only the reference random-number provider
is replaced to supply the documented portable stream. Gates are maximum pixel
error 0.002, mean absolute error 0.001, and PSNR at least 45 dB.
