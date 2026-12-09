# GLM-Image Model Family

Self-contained TensorRT-Model-Connect family for [zai-org/GLM-Image](https://huggingface.co/zai-org/GLM-Image) (`GlmImagePipeline`), implementing the `text_to_image` semantic Task (`trtmc::TextToImage`).

## Architecture

A GLM-Image `text_to_image` bundle packs four TensorRT engines alongside the host AR token embedding table and GLM BPE tokenizer:

1. **`ar_decoder.plan`** (`GlmImageForConditionalGeneration` text decoder): unified prefill + decode engine (40 layers, GQA 32/2, head dim 128, partial split-half 3D M-RoPE, 4 RMSNorms/layer, SwiGLU, `lm_head` over 16,512 vision tokens) that generates preview and target visual prior tokens, upsampled 2x nearest-neighbor for the denoiser.
2. **`text_encoder.plan`** (ByT5 `T5EncoderModel`, FP32): encodes quoted glyph spans extracted from the prompt (`'...'`, `“...”`, `"..."`, `「...」`, or `""` when unquoted) with bidirectional relative attention bias.
3. **`denoiser.plan`** (`GlmImageTransformer2DModel`): 30-layer DiT with 12-way AdaLN-Zero, QK LayerNorm, 2D split-half RoPE on the image stream, prior codebook embedding with CFG drop-before-projector, and `FlowMatchEulerDiscreteScheduler` (linear dynamic time shift).
4. **`vae_decoder.plan`** (`AutoencoderKL` decoder, FP32): unnormalizes 16-channel latents with `latents_std`/`latents_mean` and decodes RGB pixels.

## Runtime Config Fields

- `seed` (`int64`, default `0`): seed for AR sampling and Gaussian initial latents.
- `num_steps` (`int64`, default `50`): FlowMatch Euler denoising steps in `[1, num_train_timesteps - 1]`.
- `cfg_scale` (`float64`, default `1.5`): classifier-free guidance scale (active when `> 1.0`).
- `height`, `width` (`int64`): fixed output dimensions of the built bundle.
- `ar_do_sample` (`bool`, default `true`), `ar_temperature` (`float64`, default `0.9`), `ar_top_p` (`float64`, default `0.75`), `ar_top_k` (`int64`, default `16512`): AR prior-token decoding controls.

## Licensing

See `NOTICE` and `UNICODE_LICENSE.txt` in this directory for third-party notices.
