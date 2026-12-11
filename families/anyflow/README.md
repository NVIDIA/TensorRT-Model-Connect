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
