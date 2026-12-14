# Sana

Builds the complete `SanaPipeline` checkpoint
`Lawrence-cj/Sana_1600M_1024px_BF16_diffusers_ch5632` at revision
`ac84fc8e1cabb9802e3f4763ca4e5c6a287693ab` into FP32 TensorRT engines.
The family owns Gemma-2 prompt conditioning, flow prediction, deterministic
DPM-Solver++ midpoint updates, classifier-free guidance and DC autoencoder decoding.
Source BF16 weights are promoted for the requested FP32 execution path.

The `text_to_image` Task produces 1024x1024 RGB images. Defaults are 20 solver
steps, guidance 4.5 and seed 0. Optional initial latents contain exactly
`[1,32,32,32]` float values and permit numerical replay against the reference.
The initial implementation accepts ASCII prompts, lowercases and strips them,
then applies the published complex human instruction and 300-row embedding
selection. Negative conditioning uses the empty prompt. Larger profiles, other
precisions, quantization, distributed execution and dynamic KV caching are rejected.

Family E2E cases compare complete images with the pinned Diffusers 0.39.0
pipeline at 2 and 3 steps, including guided and unguided generation. Native
scheduler tests check the official three-step oracle, intermediate midpoint
updates, final zero-sigma update and invalid step order.
