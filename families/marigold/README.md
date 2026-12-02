# Marigold IID Appearance v1-1

The [appearance checkpoint](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1) estimates albedo, roughness and metallicity from one RGB image. This family exposes the SDK's `trtmc::ImagesTextToImageEdit` Task. Pass one RGB image with an empty prompt and set `output` to `albedo` (default), `roughness` or `metallicity`. Albedo is sRGB. Material maps are linear values replicated across three RGB channels.

Build an unquantized FP32 bundle with TensorRT. Both image sides default to 768 and can be set through the builder's image height and width parameters to multiples of 64 between 64 and 768. The request image must match the compiled dimensions. It can use UInt8 pixels or floats in [0, 1].

`num_steps` sets the deterministic DDIM schedule (1–50, default 4). Choose either `seed` to generate the starting noise or supply eight FP32 latent planes in the shape `[1, 8, height / 8, width / 8]` for exact replay. Each request evaluates one ensemble member.

The E2E test feeds the same PNG and replay latents to the SDK and the official Diffusers pipeline. The source photograph is listed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
