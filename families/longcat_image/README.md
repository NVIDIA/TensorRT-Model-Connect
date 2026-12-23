# LongCat-Image-Edit

LongCat-Image-Edit is a single-image, instruction-guided image editor. This family
owns the Qwen2.5-VL conditioning encoders, the LongCat transformer, the FLUX-style
VAE encoder and decoder, and flow-matching sampling.

The [meituan-longcat/LongCat-Image-Edit](https://huggingface.co/meituan-longcat/LongCat-Image-Edit)
checkpoint builds as BF16 with the TensorRT backend. The primary Task is
`images_text_to_image_edit`. A bundle has a fixed near-megapixel output profile,
1024 × 1024 by default. Supply one RGB source image whose aspect ratio resolves
to that profile under LongCat's near-megapixel resize. The Task accepts an optional
float32 replay in packed `[height / 16 × width / 16, 64]` layout. Float input
images use RGB values in [0, 1] and are quantized to uint8 for PIL-compatible
preprocessing.

Build and run from a locally cached checkpoint:

```sh
trtmc build /path/to/snapshot --precision bf16 -o longcat-edit.bundle
trtmc generate-image longcat-edit.bundle --image cat.png \
  --prompt "Turn the cat into a dog." --output dog.png
```

The denoiser runs twice per sampling step and takes almost all of the request
time, so its plan builds at TensorRT builder optimization level 3; the other
plans build at level 1. With TensorRT 11.5 and a 1024 × 1024 edit (50 steps,
guidance 4.5) level 3 makes the denoiser 1.08x faster on B200 (137.8 to
127.2 ms per call) and 1.05x on B300 (100.4 to 95.6 ms), with the same images
as level 1. Building the denoiser plan takes longer (about 2 to 6.5 minutes).

For instructions that contain literal image text, enclose the target text in
quotes. The family tokenizes quoted spans character by character, matching the
checkpoint's prompt encoder.

The E2E case replays the same initial latents through the public native Task
and the official Diffusers pipeline. It compares the edited images and records
the original source image and both outputs.
