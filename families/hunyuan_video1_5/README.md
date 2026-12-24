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
