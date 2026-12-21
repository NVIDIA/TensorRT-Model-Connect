# Mochi 1 Preview

This family runs Mochi 1 Preview through the native `text_to_video` Task.
The checkpoint uses the Diffusers layout, with five components and the
`bf16` DiT and VAE weight variants. The T5 encoder executes in FP32.

Reference checkpoint: [mojealterego/mochi-1-preview](https://huggingface.co/mojealterego/mochi-1-preview/tree/3e72b96c1186271c7e5d2c362f5e78e6828bdf5d).

Build for one GPU with resolution divisible by 16 and a frame count of
`6k + 1`. The default bundle generates 25 frames at 320×560. A bundle fixes
the resolution and frame count. At runtime, the prompt, optional negative
prompt, seed, flow steps, guidance and output FPS are configurable.
Explicit float32 initial noise uses contiguous `[C,T,H,W]` with 12
channels, spatial compression of 8 and temporal compression of 6.
