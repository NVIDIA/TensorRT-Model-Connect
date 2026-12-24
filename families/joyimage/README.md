# JoyAI-Image-Edit

This family builds the base [jdopensource/JoyAI-Image-Edit-Diffusers](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Diffusers)
checkpoint for the `images_text_to_image_edit` task. The four TensorRT stages
encode the image and instruction with Qwen3-VL, encode the source with the Wan
VAE, denoise with JoyImage, and decode the edited image with the Wan VAE.

Build a BF16 bundle for one resolution bucket. The default is 1024 by 1024.
The runtime bilinearly resizes each source to cover that bucket and center-crops
it. The family accepts one HWC RGB image, either UInt8 or normalized Float32.
Float32 pixels are converted to the nearest UInt8 before resizing. The result
is one HWC RGB Float32 image in `[0, 1]`.

```bash
python -m tensorrt_model_connect build /path/to/checkpoint --output joyimage.bundle
trtmc generate-image joyimage.bundle --image source.png \
  --prompt 'Make the red ball blue.' --output edited.png
```

Set `--seed` to control both Gaussian draws and `--num-steps` to change the
40-step schedule. The default classifier-free guidance scale is 4. The empty
negative instruction still includes the source image. The public C++ entry
point is `trtmc::ImagesTextToImageEdit`. An optional target-latent replay buffer
contains Float32 `[16, H/8, W/8]` values in CHW order. Prompts must fit the
token budget fixed at build time.

The family runs on one TensorRT device. It loads one stage at a time during
each request. The Plus transformer and video are outside this checkpoint scope.

For the exact-revision comparison, stage the checkpoint from
`tests/manifests/joyai-image-edit.json` in the Hugging Face cache. Set
`TRTMC_BINARY` to the native `trtmc` executable, `TRTMC_RUNTIME_ROOT` to the
directory containing the runtime libraries, and `TRTMC_NATIVE_BUILD_DIR` to
the configured CMake build with tests enabled. The E2E builds the
`test_joyimage_tokenizer_probe` target before comparing token IDs. Run
`pytest families/joyimage/tests/test_e2e.py --e2e-testcase joyai-image-edit-recolor`.

## Quantization

`quantization=fp8` (BF16 precision) quantizes the original checkpoint while
the denoiser plan is built; no quantized weights are stored. The default
stays `none`. No FP8 or NVFP4 export of this checkpoint is published. Only the
40 double-stream blocks change: the image and text q/k/v projections and the
image and text feed-forward projections (240 GEMMs) run as FP8 (e4m3) GEMMs
with a per-tensor weight scale amax / 448 and a static activation scale from
`fp8_activation_scales.json`. The attention output projections stay BF16
because TensorRT 11.5 cannot build an FP8 Quantize right after the fused
attention. The conditioner, the VAE, the block modulation and the final layer
stay BF16.

The activation maxima were calibrated once with `calibrate_fp8_scales.py`
(16 real edits, all 40 steps and both guidance branches, 1024 x 1024) and are
keyed by the model config `joyimage-h4096-l40-i16384`; other configs are
refused.

Measured with TensorRT 11.5, one 1024 x 1024 edit, 40 steps (conditioner
twice, VAE encoder, 80 denoiser calls, VAE decoder; engines driven from
Python):

| Build | B200 denoiser call / request | B300 denoiser call / request | Denoiser plan |
|---|---|---|---|
| BF16 (default) | 242.9 ms / 19.5 s | 224.1 ms / 18.0 s | 30.2 GiB |
| FP8 | 172.1 ms / 13.9 s (1.41x) | 173.2 ms / 13.9 s (1.29x) | 16.4 GiB |

| Build | PSNR / LPIPS vs Diffusers, B200 | PSNR / LPIPS vs Diffusers, B300 |
|---|---|---|
| BF16 (default) | 37.7 dB / 0.007 | 36.0 dB / 0.013 |
| FP8 | 36.1 dB / 0.010 | 33.6 dB / 0.017 |

Quality: mean over 8 held-out edits, the same initial noise for Diffusers BF16
and every build. NVFP4 is not offered: with the feed-forward projections in
NVFP4 the denoiser was only 1.04x faster than FP8 on both GPUs, while LPIPS
against Diffusers rose from 0.010 to 0.053 on B200.
