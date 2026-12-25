# Sana

Builds the complete `SanaPipeline` checkpoint
`Lawrence-cj/Sana_1600M_1024px_BF16_diffusers_ch5632` at revision
`ac84fc8e1cabb9802e3f4763ca4e5c6a287693ab` into BF16 TensorRT engines, the
checkpoint's own type. `--precision fp32` builds the previous FP32 network.
The family owns Gemma-2 prompt conditioning, flow prediction, deterministic
DPM-Solver++ midpoint updates, classifier-free guidance and DC autoencoder decoding.
Engines read and write FP32 tensors, so the runtime and bundle format do not
depend on the precision.

In BF16 the cross-attention scores and softmax run in FP32. The
text-conditioned query reaches a few thousand, and BF16 scores lose the
unconditional (empty prompt) branch, whose mask keeps one or two text rows.

The `text_to_image` Task produces 1024x1024 RGB images. Defaults are 20 solver
steps, guidance 4.5 and seed 0. Optional initial latents contain exactly
`[1,32,32,32]` float values and permit numerical replay against the reference.
The initial implementation accepts ASCII prompts, lowercases and strips them,
then applies the published complex human instruction and 300-row embedding
selection. Negative conditioning uses the empty prompt. Larger profiles, FP16,
quantization, distributed execution and dynamic KV caching are rejected.

Measured with TensorRT 11.5 (20 steps, guidance 4.5; GPU request = two text
encoder passes, 40 denoiser calls and the decoder):

| GPU | Denoiser call FP32 / BF16 | GPU request FP32 / BF16 | Plans FP32 / BF16 |
|---|---|---|---|
| B200 | 67.3 / 6.54 ms | 2915 / 285 ms (10.2x) | 16782 / 8368 MiB |
| B300 | 60.9 / 6.31 ms | 2651 / 274 ms (9.7x) | 16782 / 8368 MiB |

On 8 held-out prompts, the mean LPIPS (AlexNet) of the final image to the
Diffusers FP32 pipeline is 0.013 for FP32 and 0.094 for BF16 (Diffusers BF16:
0.089).

Family E2E cases compare complete images with the pinned Diffusers 0.39.0
FP32 pipeline at 2 and 3 steps, including guided and unguided generation, for
the FP32 and the BF16 build. Native scheduler tests check the official
three-step oracle, intermediate midpoint updates, final zero-sigma update and
invalid step order.
