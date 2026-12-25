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

## FP8 and NVFP4 quantization study (not shipped)

Mochi has no `quantization` option: FP8 and NVFP4 were measured and not
shipped. Setup: TensorRT 11.5, B200 and B300, 320×560, 25 frames, 40 steps,
guidance 4.5, transformer at optimization level 3. Weights were quantized from
the BF16 checkpoint (FP8: one `amax / 448` scale per tensor; NVFP4: E2M1 with
an E4M3 scale per 16 values and one FP32 scale per tensor). Activation scales
are static: `max(abs(input))` of each projection input over 24 prompts, all 40
steps and both guidance branches in PyTorch. The block projections (video and
text q/k/v and feed-forward) were quantized; the attention output projections
stay BF16 (TensorRT 11.5 cannot build an FP8 Quantize after the fused
attention), and so do the modulation, embedding and output projections, the
T5 encoder and the VAE. Quality is LPIPS (AlexNet) of the final frames on 8
held-out prompts against the BF16 engine; the BF16 engine against Diffusers
gives the floor.

| Build (quantized projections) | Transformer call B200 / B300 | Plan | LPIPS B200 / B300 |
|---|---|---|---|
| BF16 | 123.7 / 118.0 ms | 25.2 GiB | floor: 0.047 / 0.078 against Diffusers |
| FP8, all block projections | 113.5 / 107.8 ms (1.09x) | 19.1 GiB | 0.126 / 0.119 |
| FP8, video q/k/v + feed-forward | 121.8 ms (1.02x), B200 | 21.8 GiB | 0.103, B200 |
| NVFP4 feed-forward + FP8 video q/k/v | 119.3 / 112.4 ms | 20.4 GiB | 0.211 / 0.215 |

Reasons:

- Quality: every FP8 subset loses more than the BF16-to-Diffusers floor. One
  projection type alone gives LPIPS 0.065 (feed-forward down), 0.082 (video
  q/k/v), 0.097 (feed-forward up) and 0.112 (text stream, worst prompt 0.34);
  all of them together give 0.12 to 0.13. A float32 Dequantize gives the same
  loss (0.125). NVFP4 doubles the FP8 loss (0.21).
- Speed: the best FP8 build is 1.09x per transformer call, which is about 2%
  of the full request (the 80 transformer calls take about a quarter of
  it; the text encoder and the VAE decode take the rest).
- TensorRT 11.5 runs partly quantized transformers (one projection type, the
  feed-forward only, or the text stream only) at 346 to 351 ms per call on
  B200, 2.8x slower than BF16; only the two builds above with video q/k/v keep
  the BF16 speed.
