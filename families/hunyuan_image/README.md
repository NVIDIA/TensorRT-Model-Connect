# HunyuanImage 2.1

This family builds [HunyuanImage-2.1-Diffusers](https://huggingface.co/hunyuanvideo-community/HunyuanImage-2.1-Diffusers)
for the `text_to_image` Task with TensorRT. It uses BF16 for the Qwen language encoder, transformer,
and VAE and FP32 for the Glyph ByT5 encoder.

The default bundle generates one 2048×2048 image. Each bundle fixes the image geometry and text
capacity at build time. Image sides must be multiples of 64, with at most 4096 latent tokens.
`max_sequence_length` sets the Qwen text capacity, from 2 to 1000. Text inside straight or curly
quotation marks goes through the glyph encoder. Sampling accepts `seed`, `num_steps`,
`negative_prompt`, and `guidance_scale`. Request-specific latent input uses contiguous CHW FP32.

## FP8 quantization

`--quantization fp8` (with the default `bf16` precision) quantizes the transformer while the
denoiser plan is built. No FP8 checkpoint of this model exists, so the original BF16 weights get
one FP8 scale per tensor, and the input of each projection uses a static scale from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py` (max over all 50
steps and both guidance branches of 16 prompts at 2048×2048). Quantized: q/k/v and the
feed-forward projections of the 20 dual-stream blocks, q/k/v and `proj_mlp` of the 40
single-stream blocks (360 projections). Every projection that reads the attention output stays
BF16, because an FP8 Quantize right after fused attention does not build on TensorRT 11.5. The
text encoders and the VAE stay as in the default build.

TensorRT 11.5, one 2048×2048 request with 50 guided steps:

| GPU | BF16 request | FP8 request | Speedup | Denoiser call BF16 / FP8 |
|---|---|---|---|---|
| B200 | 13.27 s | 10.96 s | 1.21x | 131.5 / 108.3 ms |
| B300 | 11.40 s | 9.64 s | 1.18x | 112.9 / 95.3 ms |

The denoiser plan shrinks from 32.5 to 23.9 GiB. On 8 held-out prompts, LPIPS of the final image
against the Diffusers BF16 pipeline is 0.073 for FP8 and 0.049 for the BF16 build, with no
non-finite output.
NVFP4 for the feed-forward projections and `proj_mlp` (q/k/v kept in FP8) reached LPIPS 0.203,
2.8 times the FP8 loss, so it is not offered.
