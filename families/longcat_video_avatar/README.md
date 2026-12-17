# LongCat-Video-Avatar 1.6 (`longcat_video_avatar`)

Native TensorRT family for [`meituan-longcat/LongCat-Video-Avatar-1.6`](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6), implementing the `audio_image_text_to_video` task in BF16 with the official 8-step distilled schedule (`mix_steps=4`, `mix_alpha=1.0`, DMD `loraA` + OPSD `loraB`).

## Architecture

- **Text encoder**: UMT5-XXL (24 layers, BF16 chunks + streamed BF16 token embedding lookup, FP32 RMSNorm and attention softmax).
- **Audio encoder**: Whisper-large-v3 encoder (32 layers, FP16 compute with FP32 LayerNorm and 5-group multi-layer feature aggregation) plus native C++ 16 kHz mono Slaney log-mel extraction and 5-frame audio windowing. The demo-only `vocal_separator` ONNX step is omitted; the runtime consumes 16 kHz mono speech PCM directly (resampling and downmixing multi-channel inputs automatically).
- **Video VAE**: Wan2.1 `AutoencoderKLWan` causal 3D VAE (first-frame encoder + causal temporal-cached step decoder).
- **DiT backbone**: 48-block `LongCatVideoAvatarTransformer3DModel` split into 6 strongly typed BF16 chunks with explicit FP32 AdaLN modulation, RMSNorm/LayerNorm, 3D RoPE, and inline dual-LoRA switching (`loraA` / `loraB`).

## Build & Run

Fetch the pinned BF16 snapshot (skipping unused FP32 / `.bin` Whisper duplicates) and build from the local directory:

```bash
AVATAR_DIR=$(python3 -c '
from families.longcat_video_avatar.checkpoint import (
    AVATAR_BF16_ALLOW_PATTERNS,
    resolve_hf_snapshot,
)
print(
    resolve_hf_snapshot(
        "meituan-longcat/LongCat-Video-Avatar-1.6",
        "acfc628244201fc53fb6fe8a8903c5bac9bdf68f",
        allow_patterns=AVATAR_BF16_ALLOW_PATTERNS,
    )
)
')

trtmc build "$AVATAR_DIR" \
  -o longcat_avatar.bundle \
  --task audio_image_text_to_video \
  --precision bf16 \
  --image-height 480 \
  --image-width 832 \
  --video-num-frames 93

trtmc generate-video longcat_avatar.bundle \
  --image portrait.png \
  --audio speech.wav \
  --prompt "A speaker talking warmly to the camera in soft daylight." \
  --num-steps 8 \
  --seed 42 \
  --output output_frames
```

Companion base components (`tokenizer/`, `text_encoder/`, `vae/`) from `meituan-longcat/LongCat-Video` are resolved automatically from `model_dir`, `../LongCat-Video`, or the pinned Hugging Face revision (`hf_dependencies`).

## Security and Trust Model

Built `.bundle` files embed serialized TensorRT execution plans, which TensorRT treats as executable artifacts (see the [NVIDIA TensorRT Security Guide](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/reference/security.html)). Only load bundles produced by trusted local builds or obtained through authenticated distribution channels.
