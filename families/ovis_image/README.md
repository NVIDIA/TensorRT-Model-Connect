# Ovis-Image

`ATH-MaaS/Ovis-Image-7B` implements `text_to_image` through three FP32 TensorRT components: the complete Qwen3 text encoder, Ovis packed-latent flow transformer, and VAE decoder. Native code owns the published chat template, padding and 28-token prefix removal, classifier-free guidance with an encoded empty negative prompt, dynamic-shift Euler integration, and portable Gaussian initialization.

The initial profile generates one 512×512 RGB image on one GPU. It accepts ASCII prompts, truncated by the publisher's 284-token text input profile to 256 conditioning positions. Tokenizer control tokens are rejected. Configure `num_steps` in 1–1000, finite nonnegative `guidance_scale` (default 5), and a UInt32 `seed`; optional replay contains 65536 finite NCHW values `[1,16,64,64]` before latent packing. The seed uses the family’s portable SplitMix64/Box-Muller stream. Quantization and KV-cache controls are unsupported.

Install `requirements.txt`, then build with `trtmc build CHECKPOINT --family ovis_image --task text_to_image --precision fp32 --output model.bundle`. Production inference uses the family DSO and public Task SDK.

Configure the native build with `TRTMC_BUILD_TESTS=ON`. Build `test_ovis_image_sdk_cpp`, `trtmc_model_ovis_image`, and `trtmc_backend_trt`. Set `TRTMC_NATIVE_BUILD_DIR` to the directory containing the test executable and `TRTMC_RUNTIME_ROOT` to the directory containing the family and backend libraries.

Cache the pinned checkpoint with `hf download ATH-MaaS/Ovis-Image-7B --revision 41be1c5821a92c970d63d7eb595a2fd3fe32b22e`. Keep the Hugging Face cache available to the test. If you set `TRTMC_OVIS_IMAGE_MODEL_DIR`, use the snapshot path printed by that command.

Set `TRTMC_BINARY` and run `pytest families/ovis_image/tests --e2e-model ovis_image`. The two pinned Diffusers comparisons cover native initialization, explicit replay, unguided generation, and classifier-free guidance.
