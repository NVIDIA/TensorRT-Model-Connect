# Ovis-Image

`ATH-MaaS/Ovis-Image-7B` implements `text_to_image` through three TensorRT components: the complete Qwen3 text encoder, Ovis packed-latent flow transformer, and VAE decoder. Native code owns the published chat template, padding and 28-token prefix removal, classifier-free guidance with an encoded empty negative prompt, dynamic-shift Euler integration, and portable Gaussian initialization.

The initial profile generates one 512×512 RGB image on one GPU. It accepts ASCII prompts, truncated by the publisher's 284-token text input profile to 256 conditioning positions. Tokenizer control tokens are rejected. Configure `num_steps` in 1–1000, finite nonnegative `guidance_scale` (default 5), and a UInt32 `seed`; optional replay contains 65536 finite NCHW values `[1,16,64,64]` before latent packing. The seed uses the family’s portable SplitMix64/Box-Muller stream. KV-cache controls are unsupported.

Install `requirements.txt`, then build with `trtmc build CHECKPOINT --family ovis_image --task text_to_image --output model.bundle`. Production inference uses the family DSO and public Task SDK.

## Precision

The default build is bf16, the precision the checkpoint is published in: the text encoder, the flow transformer and the VAE decoder run with bf16 weights and products. The RMS statistic of the transformer norms is taken in fp32, and every engine input and output stays fp32, so the runtime does not depend on the build precision. `--precision fp32` keeps the previous fp32 engines (TF32 off).

TensorRT 11.5, one 512x512 request with the default 50 steps and guidance 5 (two text encodes, 100 transformer calls, one decode):

| GPU | fp32 | bf16 | speedup |
|---|---|---|---|
| B200 | 34.56 s | 1.70 s | 20.3x |
| B300 | 24.24 s | 1.23 s | 19.6x |

The bundle shrinks from 34.2 to 17.1 GiB. On 12 held-out prompts (50 steps, guidance 5, same initial latents) against the Diffusers fp32 pipeline, the bf16 build has mean LPIPS 0.053 on B200 and 0.062 on B300 (PSNR 30.2 and 29.4 dB); the Diffusers bf16 pipeline has 0.041 (31.1 dB). No output is non-finite.

Configure the native build with `TRTMC_BUILD_TESTS=ON`. Build `test_ovis_image_sdk_cpp`, `trtmc_model_ovis_image`, and `trtmc_backend_trt`. Set `TRTMC_NATIVE_BUILD_DIR` to the directory containing the test executable and `TRTMC_RUNTIME_ROOT` to the directory containing the family and backend libraries.

Cache the pinned checkpoint with `hf download ATH-MaaS/Ovis-Image-7B --revision 41be1c5821a92c970d63d7eb595a2fd3fe32b22e`. Keep the Hugging Face cache available to the test. If you set `TRTMC_OVIS_IMAGE_MODEL_DIR`, use the snapshot path printed by that command.

Set `TRTMC_BINARY` and run `pytest families/ovis_image/tests --e2e-model ovis_image`. The pinned Diffusers fp32 comparisons cover native initialization, explicit replay, unguided generation, and classifier-free guidance for the fp32 and the bf16 build; the bf16 cases have wider bounds.
