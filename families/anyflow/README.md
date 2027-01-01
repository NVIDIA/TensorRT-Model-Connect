# AnyFlow

AnyFlow runs [AnyFlow-Wan2.1-T2V-1.3B-Diffusers](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers) with TensorRT. The family uses BF16 for the denoiser and UMT5 encoder, with FP32 normalization and the FP32 Wan VAE.

Build with `--task text_to_video` for prompt-only generation or `--task video_text_to_video_edit` for a source clip followed by generated frames. The source clip supplies the fixed latent prefix and the result includes that prefix. The source must use RGB at the bundle resolution, with a frame count of `4n+1` and at least four fewer frames than the output. The source profile allows up to 17 frames.

Height and width must be multiples of 16 and no larger than 480 × 832. The output frame count must be `4n+1` and at most 81. One UTF-8 prompt uses up to 512 tokens. Text with an inconsistent legacy encoding is rejected. The released checkpoint folds guidance into its weights, so sampling uses a guidance scale of one.

Example for prompt-only generation:

```bash
python -m pip install -r families/anyflow/requirements.txt
python -m tensorrt_model_connect build nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers \
  --task text_to_video --precision bf16 --image-height 480 --image-width 832 \
  --video-num-frames 17 --output anyflow.bundle
trtmc generate-video anyflow.bundle --prompt "A sailboat crosses a lake" \
  --seed 41 --num-steps 4 --output frames
```

The optional float32 initial latents for `text_to_video` are packed as latent frames × 16 channels × latent height × latent width. An empty input uses seeded Gaussian noise.

The C and C++ SDK expose the two video Tasks. The build uses one GPU and requires C++ SentencePiece and ICU development packages for the native runtime.

## Quantization

`--quantization fp8` (with `--precision bf16`) stores the weights of the UMT5 text encoder linears as FP8. The build quantizes the original BF16 checkpoint: each of the 168 encoder linears (attention `q`, `k`, `v`, `o` and the gated feed-forward `fc1`, `gate`, `fc2` of the 24 layers) gets FP8 e4m3 weights with one per-tensor scale `max(abs(weight)) / 448`, and a Dequantize turns them back into BF16 in front of the BF16 GEMM (weight-only, W8A16). No calibration data and no stored scale file are needed. The embedding, norms, attention, the denoiser and the VAE stay as in the BF16 build. The default stays `--quantization none`.

Measured with TensorRT 11.5 at 480 × 832, 17 frames on B200 and B300 (8 held-out prompts, 1 and 4 steps, LPIPS and PSNR of the decoded frames):

| Build | Bundle | Text encoder plan | Request time | LPIPS vs BF16 build, 1 / 4 steps | PSNR vs BF16 build, 1 / 4 steps |
|---|---|---|---|---|---|
| BF16 (default) | 14.5 GiB | 10.6 GiB | — | — | — |
| FP8 | 10.2 GiB | 6.3 GiB | same (within 0.3%) | 0.021 / 0.068 | 32.0 / 24.8 dB |

The BF16 build itself is at LPIPS 0.005 / 0.024 against the Diffusers pipeline. FP8 keeps the scene, colors and motion; fine detail changes, more with 4 steps than with 1. The request time does not change: the text encoder runs once per request (BF16 / FP8: 26.4 / 27.0 ms on B200, 39.8 / 43.2 ms on B300) and the FP32 VAE takes most of the time. The embedding table (2 GiB) stays BF16.

Measured and not used (same setup, LPIPS against the BF16 build at 1 / 4 steps):

| Variant | LPIPS | Result |
|---|---|---|
| Denoiser feed-forward FP8 weights (W8A16) | 0.029 / 0.090 | denoiser plan 2.7 to 1.9 GB, bundle 5% smaller, no speedup |
| Denoiser feed-forward FP8 weights and activations, static calibrated scales | 0.036 / 0.097 | denoiser call 1.13x faster, request at most 1.02x; needs a calibrated scale file |
| Denoiser feed-forward FP8 with run-time activation scales | 0.036 / 0.096 | denoiser call 0.88x |
| Text encoder and denoiser feed-forward FP8 weights | 0.040 / 0.112 | bundle 9.4 GiB |
| Text encoder NVFP4 weights (W4A16) | 0.164 / 0.194 | 2.9x to 7.8x the FP8 loss |
