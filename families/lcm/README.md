# Latent Consistency Model runtime

The family accepts prompts of at most 65,536 UTF-8 bytes. Both SDK and legacy entry points reject larger prompts before copying or tokenizing them, bounding preprocessing work while retaining the separate CLIP context-token limit. Oversized prompts are rejected without truncation.

Supplied initial latents must have the built profile size and contain only finite FP32 values. Empty latents request seeded noise generation.
