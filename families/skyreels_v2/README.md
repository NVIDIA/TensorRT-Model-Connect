# SkyReels V2 text-to-video

The `skyreels_v2` family implements
[SkyReels-V2-T2V-14B-720P-Diffusers](https://huggingface.co/Skywork/SkyReels-V2-T2V-14B-720P-Diffusers)
through the `text_to_video` Task. The bundle contains a BF16 UMT5 encoder and
denoiser and FP32 causal VAE decoders. The family runs on one GPU and uses
UniPC flow shift 8 and 24 fps.

Build the bundle with a fixed size. The width and height are multiples of 16
and the frame count is one plus a multiple of four, up to 1280 × 720 and 121
frames. The CLI accepts `--num-steps`, `--seed`, `--guidance-scale` and
`--negative-prompt`. A replay file consists of little-endian float32 latents
in CTHW order. The width and height are divided by eight, and latent time is
`(frames - 1) / 4 + 1`.

```bash
trtmc generate-video model.bundle --prompt "A red train rolls across a sunny table." --output frames
```

The native prompt contract covers printable ASCII, a subset of Latin-1, basic
Han characters and common Chinese punctuation, plus Unicode whitespace,
fullwidth ASCII and common HTML entities. Supply normalized text. Unsupported
entities, decomposed accents and text requiring encoding repair raise an error.
