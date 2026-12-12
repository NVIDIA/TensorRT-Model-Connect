# Latte-1

The Latte family builds [Latte-1](https://huggingface.co/maxin-cn/Latte-1) and
serves the `text_to_video` task through the CLI and C/C++ SDK. The initial
profile uses FP32, sixteen 512×512 frames and one prompt per request. The bundle
contains a T5 encoder, a spatial/temporal denoiser and the default framewise
AutoencoderKL decoder. The native pipeline uses deterministic DDIM sampling
with leading timesteps. Its caption profile uses `clean_caption=False` and
`mask_feature=True` in Diffusers.

```bash
python -m tensorrt_model_connect build maxin-cn/Latte-1 --precision fp32 -o latte-1.bundle
trtmc generate-video latte-1.bundle --prompt "A red sailboat glides across a lake" --output frames
```

Supply `--seed` to repeat the Torch-compatible CPU initial noise or supply
FP32 SDK initial latents in NCTHW order, with shape `[1, 4, 16, 64, 64]`. The
model's tokenizer is exported from the checkpoint at build time. The family
uses the diffusion checkpoint as supplied, with no remote Python code.
