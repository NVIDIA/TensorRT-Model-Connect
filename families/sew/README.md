# SEW speech frame features

Builds `asapp/sew-tiny-100k` at revision
`085f3cbb05d02db02b7b4d575d4c9bb9d7689df9` as one FP32 TensorRT encoder. The
checkpoint is the headless `SEWModel`. The `audio_to_frame_features` Task returns
its complete ordered `[49,512]` output for a one-second clip; no CTC decoder or
speech transcript is implied.

Inputs contain exactly 16000 mono float32 PCM samples. Input rate is 16000 Hz;
omission selects that declared default. The family performs the published
zero-mean, unit-variance normalization, convolutional feature extraction,
squeezed transformer encoding and learned temporal upsampling.
Other durations, channel counts and sample rates are rejected by this initial
profile. Nonfinite audio, quantization, distributed execution and dynamic KV
caching are rejected.

The timing grid uses sample rate 16000, stride 320 and first nominal convolution
frame center 199.5 samples. These anchors describe frame alignment; transformer
features use contextual information. All upstream output rows are retained,
including the final row produced by upstream upsampling/padding semantics.

The manifest compares every feature for chirp and two-tone clips, including an
omitted input sample rate, through the public SDK against Transformers 5.2.0.
Gates require maximum absolute error 0.001 and cosine similarity at least 0.99999.
Native and Core protocol tests cover waveform normalization, PCM transport,
timing metadata, snapshots, malformed provider output and invalid input profiles.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only, and the FP8 recipes in this
repository run on an fp16 graph, so an fp16 build would come first.

- `asapp/sew-tiny-100k` has about 41M weights (163 MB in fp32, about 0.02 ms
  to read at about 8 TB/s). At batch 1 the engine is not bound by weight reads.
- The input is fixed at one second. The 13-layer convolutional feature encoder
  (64 to 512 channels) gives 49 frames, which are pooled 2x to about 25 rows
  before the 12 transformer layers (width 512, FFN 2048) and upsampled after
  them. The whole clip is about 1.3 G multiply-adds: about 0.95 G in
  transformer GEMMs with about 25 rows each and about 0.33 G in the
  convolutions. GEMMs this short are bound by kernel launches, not by math.
- The closest measured precedent is `wav2vec2`, the same encoder layer design:
  FP8 on the fp16 graph of `facebook/wav2vec2-base-960h` is 1.01x to 1.09x
  faster than fp16 on 2 s to 30 s clips (99 frames and more) and moves the
  logit cosine to 0.997 on average. This family returns the encoder features
  themselves and checks them at maximum absolute error 0.001 and cosine
  0.99999, which an FP8 encoder would not meet.
- NVFP4: TensorRT has no FP4 convolution, and 4-bit linear weights could save
  at most the weight-read time, which is already about 0.02 ms in fp32.
