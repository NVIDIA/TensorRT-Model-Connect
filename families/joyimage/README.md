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
