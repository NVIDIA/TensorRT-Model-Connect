# Anima

Builds `circlestone-labs/Anima-Base-v1.0-Diffusers` as a family-owned FP32
TensorRT image pipeline. The family owns Qwen3 text encoding, native Qwen BPE and
T5 Unigram tokenization, the Anima text conditioner, Cosmos Predict2 denoising,
flow-matching Euler updates, and the Qwen-Image VAE's single-frame decode path.

The initial profile produces one 64×64 RGB image, with at most 64 tokens in each
text tokenizer and 1–8 denoising steps. Conditioning keeps the checkpoint's
512-position minimum. Classifier-free guidance defaults to four; values from
one through twenty are supported. Prompts and negative prompts use the published
text encoders directly. Overlong inputs fail explicitly.

```bash
python -m tensorrt_model_connect build CHECKPOINT -o anima.bundle \
  --family anima --task text_to_image --precision fp32 \
  --image-height 64 --image-width 64 --max-sequence-length 64
trtmc generate-image anima.bundle --prompt 'a red house in a green field' \
  --num-steps 4 --guidance-scale 4 --seed 417 --output image.png
pytest families/anima/tests --e2e-model anima
```

Rebuild legacy `image_generation` bundles for the `text_to_image` v1.0 Task.
C11 and C++17 callers may pass initial latents as a typed request input.

Native seeded generation produces reproducible Gaussian initial latents. Supply
1024 finite float32 values with `--initial-latents-raw` to replay the same latent
input across implementations. The layout is `[1,16,1,8,8]`. Validation uses this
explicit input to compare the unmodified published FP32 workflow with TensorRT.

The manifest pins the checkpoint revision and reference Diffusers version.
Small-model tests compare every text, conditioner, denoiser, and VAE boundary,
as well as guidance, Euler updates, and latent denormalization. Full-checkpoint
tests cover prompt and negative-prompt changes, two step counts, repeated inputs,
invalid requests followed by recovery, seeded native repeatability, and CLI PNG
output. Image editing, video generation, quantization, parallel sharding, and
KV caching are outside this profile. Native builds require ICU and SentencePiece.
