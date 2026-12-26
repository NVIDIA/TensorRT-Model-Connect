# Perception Encoder audio frame features

This family builds `facebook/pe-a-frame-large` at revision
`d7fd29e06effc0fe5630de3b6e4ca784876a1a16` as TensorRT frame-feature extraction,
in FP16 by default (`--precision fp32` builds every layer in FP32).
The first profile accepts exactly 96000 mono PCM samples at 48000 Hz and returns
50 frames of 1024 features with a stride of 1920 PCM samples (40 ms).

The native `IAudioFeatureExtractor` Task and
`trtmc extract-audio-features model.bundle --input audio.wav` return the published
`PeAudioFrameLevelModel.get_audio_embeds()` representation. The profile contains
the complete audio path: DAC convolutions and Snake activations, codec projection,
class token and residual convolutional block, all 28 rotary-attention encoder
layers, and the frame-feature head. Text embedding and audio/text scoring are
outside this profile. The caller supplies a complete two-second clip; other
lengths, sample rates and channel counts are rejected.

```bash
trtmc extract-audio-features model.bundle --input two-seconds-48khz-mono.wav
python -m pytest families/pe_audio/tests --e2e-model pe_audio -q
```

Output JSON contains frame-major `features`, `frames`, `dim`, `sample_rate`, and
`hop_length`. Values are the upstream projected features without an additional
normalization. The family owns all mathematical topology and orchestration;
TensorRT implements all GPU computation. Batch size is one. Quantization,
parallel execution, text/image/video options and KV caches are rejected.

## Precision

FP16 builds run the 28 transformer layers and the feature head in FP16 and keep
the DAC frontend and the convolutional patch embedder in FP32; the norms take
their statistics in FP32 (the residual stream reaches about 1600, so its square
overflows FP16). TF32 stays off: with TF32 or FP16 inputs the DAC convolutions
change the features of the pure-tone fixture by about 20%. Measured with
TensorRT 11.5 (one two-second clip, median engine time):

| GPU | FP32 | FP16 | Speedup | Plan size |
|---|---|---|---|---|
| B200 | 9.94 ms | 5.70 ms | 1.74x | 4329 -> 2258 MiB |
| B300 | 9.58 ms | 5.39 ms | 1.78x | 4329 -> 2258 MiB |

Against the FP32 PyTorch model on 136 held-out clips (100 ESC-50 sounds, 36
LibriSpeech utterances), FP16 keeps a mean frame cosine similarity of 0.999997
(lowest frame 0.99998), a relative error of 0.2%, and the same ESC-50 zero-shot
labels for every clip. The FP32 DAC frontend takes most of the remaining time.
With the DAC frontend in FP16 the B200 engine takes 2.6 ms, but the relative
error grows to 2% (25% with the patch embedder in FP16 as well).

The family E2E compares nondegenerate intermediate tensors, every feature on
tones, speech, chirp and silence, repeated requests, invalid-request recovery,
and CLI execution. The FP16 case bounds each frame's cosine similarity (at least
0.9995) and the relative error of each clip (at most 2%) instead of every
value. Its fixed-length input has no padded samples; the reference uses the
published processor's all-valid padding mask. The natural speech
fixture is retained as test input; runtime plans and validation records stay
outside the source branch.
