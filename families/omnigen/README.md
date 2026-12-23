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

## Quantization

`--quantization fp8` (with the default `--precision bf16`) quantizes the
denoiser at build time; the default stays `--quantization none`. No quantized
OmniGen checkpoint exists, so the build self-quantizes the BF16 weights: one
FP8 scale `amax / 448` per weight tensor, and static per-tensor activation
scales from `fp8_activation_scales.json`. The scales were calibrated once with
`calibrate_fp8_scales.py` (max of each projection input over 24 COCO
photographs at 512x512 with 8 edit instructions, 30 steps, all three guidance
branches). The query, key and value projections and both MLP projections of
all 32 layers are FP8 (160 projections). The attention output projection, the
embeddings, the final norm and projection and the VAE are unchanged.

TensorRT 11.5, 512x512, batch 1, one denoiser call; an edit with 50 steps runs
150 calls (positive, negative and image guidance):

| GPU | BF16 call | FP8 call | Speedup | BF16 150 calls | FP8 150 calls |
|---|---|---|---|---|---|
| B200 | 36.4 ms | 30.6 ms | 1.19x | 5.45 s | 4.59 s |
| B300 | 31.9 ms | 27.7 ms | 1.16x | 4.79 s | 4.15 s |

The denoiser plan shrinks from 7.0 GiB to 3.9 GiB. Quality on 8 held-out COCO
edits (50 steps, same source pixels and starting noise; the same on B200 and
B300): against the BF16 engine the FP8 images have LPIPS 0.020 (worst 0.032)
and PSNR 29.3 dB (worst 26.0 dB). Against the Diffusers BF16 pipeline the BF16
engine has LPIPS 0.033 and the FP8 engine 0.038. No output was non-finite.

NVFP4 was measured and is not used. With the MLP projections in NVFP4 and the
attention projections in FP8 the call is 1.05x (B300) to 1.07x (B200) faster
than FP8, but LPIPS against the BF16 engine is 0.051 (2.5x the FP8 loss);
keeping `down_proj` in FP8 gives 0.044 (2.2x). The `down_proj` inputs have
heavy outliers (layer 2 amax 7232 against a median of 76 over the layers).
