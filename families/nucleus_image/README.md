# Nucleus-Image

`NucleusAI/Nucleus-Image` implements `text_to_image` with complete FP32 TensorRT Qwen3-VL conditioning, expert-choice diffusion and Qwen-Image VAE decoding. Native execution owns prompt formatting, BPE tokenization, masked text padding, patch-normalized classifier-free guidance, unit-shift Euler sampling and portable Gaussian initialization.

Builds export one checkpoint component at a time and release its PyTorch weights before TensorRT optimization. Native requests likewise load and release the text, denoising and decoding engines in sequence, preserving the intermediate tensors in owned host buffers. Peak device weight storage is bounded by the largest component.

The transformer predicts the negative Euler derivative. Native sampling applies the source's patch-normalized guidance before negating that prediction for the scheduler update.

The profile produces one 512×512 RGB image on one GPU. It accepts ASCII prompts without tokenizer control tokens and truncates the formatted input to 256 tokens. The runtime pads formatted prompts to a multiple of eight tokens, and the image attention mask excludes padding. The text graph retains hidden state `-8`. All 64 routed experts and the shared expert retain the published weights. Each routed expert uses independent matrix products. Routing scores and expert outputs accumulate in expert order, with each expert updating unique token rows. TensorRT owns GPU execution.

Configure `num_steps` from 1–1000 (default 50), finite nonnegative `guidance_scale` (default 4; at most one disables guidance), and a UInt32 `seed`. Empty negative text is fixed. Replay supplies 65536 finite NCHW values `[1,16,64,64]`; seeded initialization uses the family’s SplitMix64/Box-Muller stream. Quantization, dynamic KV caching and image conditioning are unsupported.

Install `requirements.txt`, then run `trtmc build CHECKPOINT --family nucleus_image --task text_to_image --precision fp32 --output model.bundle`. Set `TRTMC_NUCLEUS_IMAGE_MODEL_DIR`, `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT` and select `pytest families/nucleus_image/tests --e2e-model nucleus_image` for complete pinned Diffusers image comparisons, including guided replay.

Build the native target `test_nucleus_image_sdk_cpp` with `TRTMC_BUILD_TESTS=ON`. Set `TRTMC_NATIVE_BUILD_DIR` to the directory containing that executable and `TRTMC_RUNTIME_ROOT` to the runtime library directory.
