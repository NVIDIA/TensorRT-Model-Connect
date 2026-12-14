# LLaVA-NeXT-Video

Builds the pinned `llava-hf/LLaVA-NeXT-Video-7B-hf` checkpoint as FP32
TensorRT vision and causal text engines. The family owns CLIP feature selection,
2×2 average spatial pooling, the GELU projector, Vicuna's linear rotary scaling,
video placeholder expansion, tokenization, and greedy generation.

The profile accepts exactly two ordered 336×336 RGB frames, batch one, a
512-token full prefix, and up to 128 new tokens. The public C11 and C++17 `video_text_to_text` v1.0 Task accepts one user message with a video part followed by its text. Frames can use RGB bytes or finite RGB floats in [0,1]. Rebuild older `video_language_generation` bundles. Supply already cropped frames;
frame sampling and arbitrary frame resizing are outside this profile. Prompts use
the checkpoint's one-turn user/video chat template. Raw prompts are limited to
256 KiB before tokenization. Multi-turn conversations,
custom system prompts, sampling, image inputs, KV caching, and quantization are
unsupported and rejected.

```bash
python -m tensorrt_model_connect build /path/to/checkpoint -o video.bundle --family llava_next_video \
  --task video_text_to_text --precision fp32 --video-num-frames 2 \
  --image-height 336 --image-width 336 --max-sequence-length 512
trtmc describe-video video.bundle --frame first.png --frame second.png \
  --prompt 'Describe the video.' --max-new-tokens 8
pytest families/llava_next_video/tests --e2e-model llava_next_video
```

The manifest pins the checkpoint revision. Validation checks small-model vision
and decoder boundaries, exact published tokenizer behavior, both frame formats,
full-checkpoint greedy tokens and text, repeated and reversed inputs, invalid
requests followed by recovery, and the command-line frame ordering contract.
For OCRBench qualification each still image is letterboxed to 336×336 and
repeated twice for both implementations. The catalog request likewise repeats a single
image, so overriding the image replaces both frames. The direct checkpoint
test also exercises distinct and reversed frame pairs.

Native builds require ICU. The family reads the bundle’s SentencePiece BPE model directly.
