# Kandinsky 3

This family builds [Kandinsky 3](https://huggingface.co/kandinsky-community/kandinsky-3) for the
`text_to_image` task. The supported checkpoint is the original Diffusers pipeline revision
`bf79e6c219da8a94abb50235fdc4567eb8fb4632`. The builder preserves the mixed FP16/FP32 checkpoint weights while promoting computation to
FP32 and produces TensorRT engines for the T5 encoder, Kandinsky 3 UNet, and MoVQ decoder. The native family
runs SentencePiece Unigram tokenization and the DDPM sampling loop. It needs no Python or
Hugging Face libraries during inference.

The bundle fixes one square image profile at build time (512 or 1024 pixels) and uses up to
128 text tokens. It supports one image per request on a single GPU. The native sampler uses
25 steps by default and supports guidance and negative prompts. The public Task can also
supply initial FP32 NCHW latents in the bundle's latent shape `(1, 4, size / 8, size / 8)`.

Install the family requirements and build from a locally cached checkpoint snapshot.

```sh
trtmc build "$CHECKPOINT" --family kandinsky3 --task text_to_image --precision fp32 \
  --image-height 512 --image-width 512 -o kandinsky3.bundle
trtmc generate-image kandinsky3.bundle --prompt "An orange on a blue plate" --output orange.png
```

The bundle also works with the C and C++ Task APIs.

Configure the native build with `TRTMC_BUILD_TESTS=ON` and build `test_kandinsky3_tokenizer`.
Set `TRTMC_NATIVE_BUILD_DIR` to the build directory containing that executable, set
`TRTMC_BINARY` to the native CLI, and set `TRTMC_RUNTIME_ROOT` to the runtime library directory.
Cache the pinned checkpoint and run `pytest families/kandinsky3/tests --e2e-model kandinsky3`.
Both implementations receive the same prompt and initial-latent file and replay the same scheduler noise.
