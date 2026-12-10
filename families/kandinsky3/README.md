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

Install the family requirements and build an offline snapshot using the normal
[model build command](../../website/docs/extend/add-model-family.md). Then pass the bundle to
`trtmc generate-image` or open it through the C or C++ Task API.

Set `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT` to a native build, cache the pinned checkpoint,
and run `pytest families/kandinsky3/tests --e2e-model kandinsky3` to compare native output with
Diffusers. Each case passes the same prompt and explicit initial-latent file through both paths
and replays the scheduler noise using the chosen seed.
