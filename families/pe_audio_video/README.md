# PE audiovisual

Builds `facebook/pe-av-large` as five TensorRT engines (FP16 by default,
`--precision fp32` for FP32) for joint audiovisual and text embeddings. The
family owns the DAC audio frontend, audio transformer, EVA vision transformer and
latent pooling, video transformer, temporal alignment, audiovisual fusion,
ModernBERT text encoder, and trained contrastive projections.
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
  --family pe_audio_video --task audio_video_text_embedding \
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
recovery, and both CLI input forms. FP8 quantization is described below; other
quantization modes, parallel sharding, and KV caching are unsupported.

## Precision

FP16 builds run the audio, vision, video, fusion and text transformers, the
pooling and the heads in FP16. The DAC frontend and the audio patch embedder
stay FP32, and every norm takes its statistics in FP32 (the audio residual
stream reaches about 1600, so its square overflows FP16). TF32 stays off: with
TF32 or FP16 inputs the DAC convolutions change the features of a pure tone by
about 20%. Engine inputs and outputs stay FP32, so the runtime is unchanged.
Measured with TensorRT 11.5 (median engine time of one clip with two frames and
one 64-token text):

| GPU | Engine | FP32 | FP16 | Speedup |
|---|---|---|---|---|
| B200 | audio | 9.92 ms | 5.69 ms | 1.74x |
| B200 | vision (two frames) | 20.18 ms | 1.94 ms | 10.4x |
| B200 | video + fusion | 2.86 ms | 0.72 ms | 3.97x |
| B200 | text | 2.43 ms | 0.93 ms | 2.61x |
| B200 | all five | 35.39 ms | 9.28 ms | 3.81x |
| B300 | all five | 34.09 ms | 9.24 ms | 3.69x |

The five plans shrink from 8487 MiB to 4344 MiB. Against the FP32 PyTorch model on
96 held-out items (a two-second ESC-50 or LibriSpeech clip with two COCO
validation images, and a sound label, transcript or caption as text), FP16 keeps
the lowest audiovisual-embedding cosine similarity at 0.99995 and the lowest
text-embedding cosine at 0.99993, with relative errors of at most 0.6% (B200 and
B300). The top-1 text-to-media match among the 96 items is the same as for
the FP32 model for at least 95 of the 96 texts. The FP32 DAC frontend takes
most of the FP16 time.

The FP16 E2E case bounds the cosine similarity and the relative error of each
media and text embedding instead of every value.

## Quantization

`--precision fp16 --quantization fp8` runs every projection of the four media
engines as FP8 (e4m3) GEMMs: the query, key, value, output, gate, up and down
projections of the audio (28 layers), video (4 layers) and fusion (6 layers)
transformers and the qkv, output, fc1 and fc2 projections of the 24 vision
blocks. There is no FP8 checkpoint of PE-AV; the build quantizes the original
checkpoint: one weight scale per projection (`max|w| / 448`) and one static input
scale per projection, calibrated once with ModelOpt `FP8_DEFAULT_CFG` (max
calibration) on 96 clips with two COCO validation images each, and stored in
`fp8_activation_scales.json` for this model config. Another model config raises
and names the calibration tool (`calibrate_fp8_scales.py`). The text engine
stays FP16: its MLP output projections have input scales up to 150 times the
median of their kind, and FP8 text has a 7% relative error even with those kept
FP16. Measured with TensorRT 11.5 (median engine time, all five engines):

| GPU | FP16 (default) | FP8 | Speedup | Plan size |
|---|---|---|---|---|
| B200 | 9.34 ms | 8.49 ms | 1.10x | 4344 -> 2662 MiB |
| B300 | 9.35 ms | 8.34 ms | 1.12x | 4348 -> 2665 MiB |

Against the FP32 PyTorch model on the 96 held-out items, FP8 keeps the lowest
audiovisual-embedding cosine similarity at 0.9993 (relative error 2.1%), leaves
the text embeddings at the FP16 values, and the top-1 text-to-media match is the
same for 95 of the 96 texts, with no non-finite value. The FP8 E2E case bounds
each media embedding's cosine similarity (at least 0.99) and relative error (at
most 10%); a build with every input scale multiplied by 0.1 or 0.3 fails it.

For the E2E test, cache the pinned checkpoint or set
`TRTMC_PE_AUDIO_VIDEO_MODEL_DIR` to its local directory. Set
`TRTMC_RUNTIME_ROOT` to the native runtime directory. Configure the helper
build with `TRTMC_BUILD_TESTS=ON` and set `TRTMC_NATIVE_BUILD_DIR` when that
build tree is separate from the runtime directory.

```bash
pytest families/pe_audio_video/tests --e2e-model pe_audio_video
```
