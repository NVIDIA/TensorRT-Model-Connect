# Kandinsky 2.1

This family builds unquantized FP32 TensorRT engines for the
[kandinsky-community/kandinsky-2-1](https://huggingface.co/kandinsky-community/kandinsky-2-1)
decoder and the corresponding official Kandinsky 2.1 prior. The bundle serves
the `text_to_image` Task on one GPU. A build fixes the image dimensions, which
default to 512 by 512. Each dimension must be a multiple of 64 in [64, 768].

The builder uses the decoder's safetensors files and the pinned
[kandinsky-community/kandinsky-2-1-prior](https://huggingface.co/kandinsky-community/kandinsky-2-1-prior)
snapshot. For offline builds, cache both snapshots at the revisions named in
`tests/manifests/kandinsky-2-1.json` and set `HF_HUB_OFFLINE=1`.

The runtime accepts up to 4096 UTF-8 bytes each for the prompt and optional
`negative_prompt`. Each tokenizer then truncates to its 77-token input window.
The runtime also accepts an optional FP32 decoder latent in
`[4, height / 8, width / 8]` layout. The seed drives the prior and, when no
decoder latent is provided, the decoder's initial sample. The prior defaults
to 25 UnCLIP steps and the decoder to 50 DDIM steps.
