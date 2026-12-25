# Kandinsky 3

This family builds [Kandinsky 3](https://huggingface.co/kandinsky-community/kandinsky-3) for the
`text_to_image` task. The supported checkpoint is the original Diffusers pipeline revision
`bf79e6c219da8a94abb50235fdc4567eb8fb4632`. The builder produces TensorRT engines for the T5
encoder, Kandinsky 3 UNet, and MoVQ decoder, in fp16 by default (see Precision). The native family
runs SentencePiece Unigram tokenization and the DDPM sampling loop. It needs no Python or
Hugging Face libraries during inference.

The bundle fixes one square image profile at build time (512 or 1024 pixels) and uses up to
128 text tokens. It supports one image per request on a single GPU. The native sampler uses
25 steps by default and supports guidance and negative prompts. The public Task can also
supply initial FP32 NCHW latents in the bundle's latent shape `(1, 4, size / 8, size / 8)`.

Install the family requirements and build from a locally cached checkpoint snapshot.

```sh
trtmc build "$CHECKPOINT" --family kandinsky3 --task text_to_image \
  --image-height 512 --image-width 512 -o kandinsky3.bundle
trtmc generate-image kandinsky3.bundle --prompt "An orange on a blue plate" --output orange.png
```

The bundle also works with the C and C++ Task APIs.

Configure the native build with `TRTMC_BUILD_TESTS=ON` and build `test_kandinsky3_tokenizer`.
Set `TRTMC_NATIVE_BUILD_DIR` to the build directory containing that executable, set
`TRTMC_BINARY` to the native CLI, and set `TRTMC_RUNTIME_ROOT` to the runtime library directory.
Cache the pinned checkpoint and run `pytest families/kandinsky3/tests --e2e-model kandinsky3`.
Both implementations receive the same prompt and initial-latent file and replay the same scheduler noise.

## Precision

`--precision fp16` (default) runs the UNet and MoVQ in fp16; engine inputs and outputs stay
FP32 and every GroupNorm computes in FP32. The T5 encoder keeps its FP32 graph in both
precisions: one call per image takes 46 to 53 ms, and fp16 T5 changed one of 16 test images
completely (LPIPS 0.30), bf16 T5 still moved images by LPIPS 0.017. `--precision fp32` keeps
the checkpoint weights promoted to FP32 in all three engines (TF32 off). The MoVQ engine builds
with a 16 GiB workspace: TensorRT 11.5 finds no 1024-pixel MoVQ tactic within 4 GiB.

Measured with TensorRT 11.5 at 1024×1024, 25 steps and guidance 3 (50 UNet calls, one T5 and
one MoVQ call per image). The plans take 38.5 GiB in fp16 and 46.9 GiB in FP32 (T5 32.5 GiB in
both; UNet 5.7 vs 13.6 GiB; MoVQ 0.3 vs 0.8 GiB).

| GPU | Precision | UNet call (ms) | MoVQ (ms) | Image (ms) |
|---|---|---|---|---|
| B200 | fp32 | 78.81 | 540.0 | 4533 |
| B200 | fp16 | 10.15 | 47.1 | 608 (7.5x) |
| B300 | fp32 | 75.97 | 522.9 | 4367 |
| B300 | fp16 | 10.16 | 47.9 | 602 (7.3x) |

On 16 held-out Parti prompts (seeded noise, 25 DDPM steps) the fp16 images differ from the
Diffusers FP32 pipeline by LPIPS 0.028 mean, 0.094 worst, and PSNR 32.8 dB mean, 24.7 dB worst
(B200), and by LPIPS 0.034, 0.120 worst, and PSNR 32.0 dB, 19.0 dB worst (B300). The FP32
engines match the pipeline at PSNR 80 dB. For scale, the PyTorch UNet and MoVQ in fp16 (the
publisher's fp16 variant) differ from FP32 by LPIPS 0.017 mean, 0.057 worst: the sampler
amplifies small fp16 differences over the steps. No output was non-finite. A bf16 UNet does not build with TensorRT 11.5 (no bf16 tactic for the 2×2
stride-2 transposed convolution in a strongly typed network).
