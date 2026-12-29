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

## Quantization

`--quantization fp8` quantizes the DiT at build time from the BF16 checkpoint (no FP8
checkpoint of this model is published); the default stays `none`. Only the DiT chunk plans
change; the text encoder, audio encoder, VAE, conditioning, input and output plans stay as
they are, and so do the runtime and `runtime.json`.

- FP8 (W8A8) in each of the 48 blocks: `attn.qkv`, `cross_attn.q_linear`,
  `audio_cross_attn.q_linear`, `ffn.w1`, `ffn.w3`. Weight scale `max(abs(w)) / 448` per
  tensor, computed at build time; static per-tensor input scales `max(abs(x)) / 448` from
  `fp8_activation_scales.json`. Only the base weight is FP8: the `loraA` / `loraB` branches
  stay BF16 on the unquantized input.
- Kept BF16: `ffn.w2` (its input is heavy-tailed, block maxima from about 1e3 to 1.4e6;
  quantizing it gave 3x the loss for 3% more DiT speed), the attention output projections,
  the text and audio key/value projections (512 and 32 rows), AdaLN, embedders and the
  final layer.
- Scales: `calibrate_fp8_scales.py` (developer tool) runs the PyTorch reference of the E2E
  test on 6 portrait / speech cases (480x832, 93 frames, 8 steps, both LoRA phases) and
  records the input maximum of each projection. Other model configs raise and point to it.

Measured with TensorRT 11.5.0.63, 480x832, 93 frames, 8 steps, native runtime
(`trtmc generate-video`, request time):

| GPU | Build | Bundle | DiT chunk (8 blocks) | Request | Speedup | PSNR / LPIPS vs BF16 build |
|---|---|---|---|---|---|---|
| B200 | `none` | 47.4 GiB | 344.6 ms | 139.9 s | 1.00x | – |
| B200 | `fp8` | 39.7 GiB | 304.4 ms | 133.8 s | 1.05x | 39.1 dB / 0.004 |
| B300 | `none` | 47.4 GiB | 304.0 ms | 218.8 s | 1.00x | – |
| B300 | `fp8` | 39.7 GiB | 271.0 ms | 211.4 s | 1.03x | 37.3 dB / 0.006 |

The DiT is only about 7 to 12% of the request time (48 chunk calls per request), so the
1.12x to 1.13x DiT gain gives 1.03x to 1.05x per request; the bundle is 16% smaller. The B300
requests were timed alternately (BF16, FP8, BF16, FP8) on a node shared with other jobs,
which made its host-side work slower than on B200. The quality columns are the mean over
held-out cases (3 on B200, 6 on B300) against the BF16 build on the same GPU; for scale, the
BF16 build is 26.8 dB / LPIPS 0.051 from the PyTorch reference (6 cases, B200). No output
was non-finite.

NVFP4 was measured and is not shipped: NVFP4 W4A4 on the same projections (self-quantized,
E2M1 with e4m3 block-16 scales) gave a 36.3 GiB bundle and 1.02x the FP8 request speed on
B200 (266.5 ms vs 271.0 ms per DiT chunk on B300), but LPIPS 0.022 against the BF16 build,
6x the FP8 loss (the limit is about 2x).

## Security and Trust Model

Built `.bundle` files embed serialized TensorRT execution plans, which TensorRT treats as executable artifacts (see the [NVIDIA TensorRT Security Guide](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/reference/security.html)). Only load bundles produced by trusted local builds or obtained through authenticated distribution channels.
