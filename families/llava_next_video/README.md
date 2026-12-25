# LLaVA-NeXT-Video

Builds the pinned `llava-hf/LLaVA-NeXT-Video-7B-hf` checkpoint as FP16 (default)
or FP32 TensorRT vision and causal text engines. The family owns CLIP feature selection,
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
  --task video_text_to_text --precision fp16 --video-num-frames 2 \
  --image-height 336 --image-width 336 --max-sequence-length 512
trtmc describe-video video.bundle --frame first.png --frame second.png \
  --prompt 'Describe the video.' --max-new-tokens 8
pytest families/llava_next_video/tests --e2e-model llava_next_video
```

## Precision

With `--precision fp16` (the default) the CLIP, projector and Vicuna
projections run as FP16 GEMMs and the token embedding table is stored in FP16.
The patch embedding, the layer and RMS norms, the attention scores and softmax,
the activations, the residual stream and the one-row language-model head stay
FP32, so the engine inputs and outputs are unchanged. `--precision fp32` builds
the all-FP32 engines (TF32 off). A checkpoint value outside the FP16 range
raises.

TensorRT 11.5, both engines of one precision built and timed in one job per
GPU (medians of 7 interleaved rounds). The text engine runs the full 512-row
prefix once per generated token; a request is the vision engine plus 64 text
calls:

| GPU | Precision | Text call | Vision | 64-token request | Text / vision plan |
|---|---|---|---|---|---|
| B200 | FP32 | 152.1 ms | 18.8 ms | 9.75 s | 25.1 / 1.16 GiB |
| B200 | FP16 | 13.0 ms | 4.5 ms | 0.83 s | 12.8 / 0.59 GiB |
| B300 | FP32 | 132.3 ms | 18.3 ms | 8.48 s | 25.1 / 1.16 GiB |
| B300 | FP16 | 11.9 ms | 4.5 ms | 0.77 s | 12.8 / 0.59 GiB |

FP16 makes a request 11.7x faster on B200 and 11.0x faster on B300. Against
the Transformers FP32 model on 24 held-out two-frame clips (COCO validation
images with a shifted crop as the second frame, eight questions) and 32
teacher-forced answer tokens each, the FP16 engines reach a mean KL divergence
of 0.000014 on B200 and 0.000078 on B300 with 99.9% and 99.6% top-1 agreement
(FP32 engines: 0.0000025, 100%), and no non-finite logit.

The manifest pins the checkpoint revision. Validation checks small-model vision
and decoder boundaries, exact published tokenizer behavior, both frame formats,
full-checkpoint greedy tokens and text, repeated and reversed inputs, invalid
requests followed by recovery, and the command-line frame ordering contract.
The FP32 manifest must reproduce the Transformers FP32 greedy tokens exactly.
The FP16 manifest is compared with the same FP32 model: forced through the
native tokens, it must rank each of them within the tolerance of
`tests/thresholds/<case>.json` of its top logit, and the bundle's engines must
stay below the mean KL bound along a 48-token teacher-forced description.
For OCRBench qualification each still image is letterboxed to 336×336 and
repeated twice for both implementations. The catalog request likewise repeats a single
image, so overriding the image replaces both frames. The direct checkpoint
test also exercises distinct and reversed frame pairs.

Native builds require ICU. The family reads the bundle’s SentencePiece BPE model directly.
