# Sana

Builds the complete `SanaPipeline` checkpoint
`Lawrence-cj/Sana_1600M_1024px_BF16_diffusers_ch5632` at revision
`ac84fc8e1cabb9802e3f4763ca4e5c6a287693ab` into BF16 TensorRT engines, the
checkpoint's own type. `--precision fp32` builds the previous FP32 network.
The family owns Gemma-2 prompt conditioning, flow prediction, deterministic
DPM-Solver++ midpoint updates, classifier-free guidance and DC autoencoder decoding.
Engines read and write FP32 tensors, so the runtime and bundle format do not
depend on the precision or the quantization.

In BF16 the cross-attention scores and softmax run in FP32. The
text-conditioned query reaches a few thousand, and BF16 scores lose the
unconditional (empty prompt) branch, whose mask keeps one or two text rows.

The `text_to_image` Task produces 1024x1024 RGB images. Defaults are 20 solver
steps, guidance 4.5 and seed 0. Optional initial latents contain exactly
`[1,32,32,32]` float values and permit numerical replay against the reference.
The initial implementation accepts ASCII prompts, lowercases and strips them,
then applies the published complex human instruction and 300-row embedding
selection. Negative conditioning uses the empty prompt. Larger profiles, FP16,
NVFP4, distributed execution and dynamic KV caching are rejected.

Measured with TensorRT 11.5 (20 steps, guidance 4.5; GPU request = two text
encoder passes, 40 denoiser calls and the decoder):

| GPU | Denoiser call FP32 / BF16 | GPU request FP32 / BF16 | Plans FP32 / BF16 |
|---|---|---|---|
| B200 | 67.3 / 6.54 ms | 2915 / 285 ms (10.2x) | 16782 / 8368 MiB |
| B300 | 60.9 / 6.31 ms | 2651 / 274 ms (9.7x) | 16782 / 8368 MiB |

On 8 held-out prompts, the mean LPIPS (AlexNet) of the final image to the
Diffusers FP32 pipeline is 0.013 for FP32 and 0.094 for BF16 (Diffusers BF16:
0.089).

## FP8

No FP8 or NVFP4 checkpoint of Sana 1600M is published, so `--quantization fp8`
(with the default BF16 precision) quantizes the original checkpoint while the
engine is built. The two dense 1x1 convolutions of the feed-forward
(`ff.conv_inverted`, `ff.conv_point`) of all 20 transformer blocks get
per-tensor FP8 weights with scale `amax / 448` and static per-tensor input
scales from `fp8_activation_scales.json`. The scales were calibrated once with
`calibrate_fp8_scales.py` (maximum input over 32 prompts, all 20 steps and both
guidance branches of the Diffusers BF16 pipeline). FP8 weights are never
stored. Attention, the text encoder and the decoder stay as in the BF16 build.
The default stays `--quantization none`.

Measured with TensorRT 11.5 (same request as above):

| GPU | Denoiser call BF16 / FP8 | GPU request BF16 / FP8 | Denoiser plan BF16 / FP8 |
|---|---|---|---|
| B200 | 6.54 / 7.48 ms | 285 / 322 ms (0.88x) | 3071 / 2353 MiB |
| B300 | 6.31 / 7.26 ms | 274 / 312 ms (0.88x) | 3071 / 2353 MiB |

FP8 is slower at this size (1024 tokens per guidance row): the FP8 GEMMs and
their quantize steps take longer than the BF16 convolutions. It is within 0.8x
of BF16 and makes the plan smaller (bundle 8.18 -> 7.48 GiB). On the 8 held-out prompts the mean
LPIPS to the Diffusers FP32 pipeline is 0.098 (BF16: 0.094), and 0.040 to the
BF16 engine; no non-finite value. Adding the self-attention q, k, v projections
is 2% faster but raises the LPIPS to 0.103.

Family E2E cases compare complete images with the pinned Diffusers 0.39.0
FP32 pipeline at 2 and 3 steps, including guided and unguided generation, for
the FP32, BF16 and FP8 builds. Native scheduler tests check the official
three-step oracle, intermediate midpoint updates, final zero-sigma update and
invalid step order.
