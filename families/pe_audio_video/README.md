# PE audiovisual

Builds `facebook/pe-av-large` as five FP32 TensorRT engines for joint audiovisual
and text embeddings. The family owns the DAC audio frontend, audio transformer,
EVA vision transformer and latent pooling, video transformer, temporal alignment,
audiovisual fusion, ModernBERT text encoder, and trained contrastive projections.
It returns the checkpoint's projection vectors without adding normalization.

The initial profile accepts a two-second mono clip at 48 kHz, exactly two ordered
336×336 RGB frames, and text with at most 64 tokens including CLS and SEP. Audio
contains 96,000 finite float samples in [-1,1]. Frames may contain RGB bytes or
finite RGB floats in [0,1]. Supply preselected frames from the same clip; the
checkpoint aligns their hidden states to the 50 audio frames by nearest neighbor.
Audio resampling, frame selection, and arbitrary image resizing are outside this
profile.

```bash
python -m tensorrt_model_connect build CHECKPOINT -o pe-av.bundle \
  --family pe_audio_video --task audio_video_text_embedding --precision fp32 \
  --max-sequence-length 64 --image-height 336 --image-width 336 --video-num-frames 2
trtmc embed-av pe-av.bundle --text 'The sound and view of a car.'
trtmc embed-av pe-av.bundle --audio clip.wav --frame first.png --frame second.png
```

Native `IAudioVideoTextEmbedding` exposes text and paired-media methods returning
1024-dimensional vectors. The native byte BPE tokenizer preserves the published
NFC normalization, normalized added tokens, and CLS/SEP framing. Runtime execution
uses TensorRT; tokenization and RGB input conversion use the CPU. Native builds
require ICU.

The manifest pins the checkpoint revision. Validation compares all five
small-model mathematical paths against FP32, including padded text attention,
reversed frames, and the trained heads. Full-checkpoint tests cover real speech,
synthetic audio, silence, both RGB formats, repeated requests, invalid-request
recovery, and both CLI input forms. Quantization, parallel sharding, and KV caching
are unsupported.

For the E2E test, cache the pinned checkpoint or set
`TRTMC_PE_AUDIO_VIDEO_MODEL_DIR` to its local directory. Set
`TRTMC_RUNTIME_ROOT` to the native runtime directory. Configure the helper
build with `TRTMC_BUILD_TESTS=ON` and set `TRTMC_NATIVE_BUILD_DIR` when that
build tree is separate from the runtime directory.

```bash
pytest families/pe_audio_video/tests --e2e-model pe_audio_video
```
