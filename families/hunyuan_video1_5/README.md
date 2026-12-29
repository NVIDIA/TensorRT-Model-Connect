# HunyuanVideo 1.5

This family builds [HunyuanVideo-1.5-Diffusers-480p_t2v](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v)
for the `text_to_video` Task with TensorRT. It uses BF16 for the Qwen2.5-VL text encoder, 3D video
transformer, and 3D causal VAE decoder, and FP32 for the Glyph ByT5 encoder.

The default bundle generates 121 frames at 480x848 (16:9). Each bundle fixes frame count, spatial
geometry, and Qwen text capacity at build time. Height and width must be positive multiples of 16
up to 4096 with at most 4,096 latent spatial tokens per frame, and frame counts follow `4k + 1` up
to 257 frames with at most 65,536 total latent tokens.
`max_sequence_length` sets the Qwen text capacity from 2 to 1000. Text inside straight or curly
double quotation marks goes through the Glyph ByT5 encoder (256 tokens). Sampling accepts `seed`,
`num_steps`, `negative_prompt`, `guidance_scale`, `fps`, `height`, `width`, and `num_frames`.
Request-specific latent input uses contiguous CTHW float32.

Each joint-attention layer of the video transformer gets its own copy of the key-padding mask:
TensorRT 11.5 does not fuse attention layers that share one mask computed in the graph, so the
121-frame default failed to build and shorter clips ran unfused softmax attention. The VAE
decoder engine is built with a 64 GiB TensorRT workspace: its full-resolution layers need more than
48 GiB at 121 frames, and the engine uses about 65 GiB of device memory there.

## Quantization

`quantization="fp8"` (with `precision="bf16"`) quantizes the video transformer at build time from
the BF16 checkpoint: W8A8, a per-tensor weight scale `amax / 448` and a static per-tensor input
scale from `fp8_activation_scales.json`. The quantized projections are the q, k and v projections
and the feed-forward layers of both streams (video and text) of dual-stream blocks 2 to 51; the
first and last two blocks, the attention output projections, the token refiner, the embedders and
the text encoders and VAE stay BF16. The scales were calibrated with `calibrate_fp8_scales.py`
(Diffusers BF16, 16 prompts at 33 frames and 3 at 121 frames, 480x848, 20 steps) and are tied to
this checkpoint; another checkpoint is refused. Default stays `quantization="none"`.

TensorRT 11.5, 121 frames at 480x848, 20 steps, native runtime:

| GPU | Request BF16 / FP8 | Transformer engine BF16 / FP8 |
|---|---|---|
| B200 | 79.1 / 75.5 s (1.05x) | 15.44 / 11.16 GiB |
| B300 | 81.8 / 79.6 s (1.03x) | 15.44 / 11.16 GiB |

Attention is 86% to 89% of the transformer time at this size, so FP8 GEMMs give a small speedup;
the main gain is the 28% smaller transformer engine. Video diffusion is sensitive to small
numerical changes: over 6 prompts the LPIPS between the FP8 and BF16 videos is 0.47 to 0.50
(PSNR 14.1 to 14.5 dB); BF16 bundles built and run on B200 and on B300 already differ by 0.29
(18.8 dB). NVFP4 for the feed-forward layers was measured and is not used: no gain over FP8
(1.00x to 1.02x) and LPIPS 0.62 against BF16.
