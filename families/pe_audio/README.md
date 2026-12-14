# Perception Encoder audio frame features

This family builds `facebook/pe-a-frame-large` at revision
`d7fd29e06effc0fe5630de3b6e4ca784876a1a16` as FP32 TensorRT frame-feature extraction.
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
TensorRT implements all GPU computation. Batch size is one. FP16, quantization,
parallel execution, text/image/video options and KV caches are rejected.

The family E2E compares nondegenerate intermediate tensors, every feature on
tones, speech, chirp and silence, repeated requests, invalid-request recovery,
and CLI execution. Its fixed-length input has no padded samples; the reference
uses the published processor's all-valid padding mask. The natural speech
fixture is retained as test input; runtime plans and validation records stay
outside the source branch.
