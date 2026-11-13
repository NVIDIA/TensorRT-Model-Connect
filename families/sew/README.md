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
