# CogView4 Model Family

Self-contained TensorRT-Model-Connect family for [zai-org/CogView4-6B](https://huggingface.co/zai-org/CogView4-6B) (`CogView4Pipeline`), implementing the `text_to_image` semantic Task (`trtmc::TextToImage`).

## Architecture

A CogView4 `text_to_image` bundle packs three TensorRT engines alongside the host GLM token embedding table and ByteLevel BPE tokenizer:

1. **`text_encoder.plan`** (`GlmModel`, layers `0 .. num_hidden_layers - 2`): causal GQA encoder (32 query heads, 2 KV heads, head dim 128, interleaved partial RoPE, RMSNorm, SwiGLU MLP) producing `hidden_states[-2]` over prompts tokenized with `[gMASK] <sop>` and left-padded with `pad_token_id` to a multiple of 16.
2. **`denoiser.plan`** (`CogView4Transformer2DModel`): 28-layer joint text-image DiT with 12-way AdaLN-Zero, QK LayerNorm, resolution-scaled 2D split-half RoPE on image patches, SDXL-style `(original_size, crop_coords, target_size)` conditioning, shared `gelu-approximate` MLP, and `FlowMatchEulerDiscreteScheduler` (linear dynamic time shift).
3. **`vae_decoder.plan`** (`AutoencoderKL` decoder, FP32): scales 16-channel latents by `1 / scaling_factor` and decodes RGB pixels.

Supported build precisions are `bf16` (default) and `fp32`.

## Runtime Config Fields

- `seed` (`int64`, default `0`): seed for Gaussian initial latents when `initial_latents` is empty.
- `num_steps` (`int64`, default `50`): FlowMatch Euler denoising steps in `[1, num_train_timesteps]`; an override must also produce strictly decreasing truncated timesteps and strictly decreasing float32 shifted sigmas or the scheduler rejects it.
- `cfg_scale` (`float64`, default `5.0`): classifier-free guidance scale (active when `> 1.0`).
- `negative_prompt` (`string`, default `""`): negative prompt encoded when `cfg_scale > 1.0`.
- `height`, `width` (`int64`): fixed output dimensions of the built bundle.
- `original_height`, `original_width` (`int64`, default bundle `height`, `width`): SDXL micro-conditioning original size.
- `crop_top`, `crop_left` (`int64`, default `0`, `0`): SDXL micro-conditioning top-left crop coordinates.

## Licensing

See `NOTICE` and `UNICODE_LICENSE.txt` in this directory for third-party notices, and the repository root `ASSET_LICENSES.md` for media asset licenses.
