# Granite Speech Plus

This family owns `ibm-granite/granite-speech-4.1-2b-plus`, revision
`e69efe37f97b6283c61f5a8dadda2b3eb67765d6`, through the public `speech_transcription` Task
and `trtmc transcribe`.

Rebuild older `transcription` bundles for the C11 and C++17 Task SDKs.

The first profile accepts exactly 4.16 seconds of mono audio at 16 kHz
(66560 samples) and returns greedy English transcription with up to 128 output
tokens. The source-language default is `en`. The model receives its published
one-turn transcription prompt and default system message. The text profile
holds 256 tokens including the 83-token prompt and audio placeholders.

The family owns CPU reflection padding, Hann FFT and log-mel frontend. All
conformer blocks, CTC feedback, intermediate-layer concatenation, windowed
Q-Former and YaRN Granite decoder execute through TensorRT. The native runtime
decodes exported byte vocabulary data without Python, PyTorch or TorchAudio.
Other clip lengths, translation, other language hints, beam search, timestamps,
segmentation, sharding and quantization are outside this profile.

```sh
trtmc transcribe model.bundle --input speech-4.16s.wav --max-output-tokens 64
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/granite_speech_plus/tests --e2e-model granite_speech_plus -q
```

The selected checkpoint test compares the native frontend, every loaded tensor,
small-model stages including partial attention blocks, exact generated token IDs
and text, repeated and rejected requests, recovery, and CLI output. These checks
make no WER, language-coverage or performance claim. The speech fixture is a
family-local copy of the repository fixture used by the FunASR Nano tests.

## Precision

The checkpoint is stored in bf16, and bf16 is the default (`--precision bf16`);
`--precision fp32` builds the FP32 engines, which match the FP32 Transformers model
token for token. The bf16 engines keep the norm statistics, the conformer attention
scores with their relative-position term and mask, the CTC Softmax and every engine
input and output in FP32, so the runtime and `runtime.json` are the same for both
precisions.

TensorRT 11.5, GPU time, bf16 against FP32 (B200 / B300): audio engine 2.17 / 2.33 ms
against 10.32 / 9.87 ms (4.8x / 4.2x), text engine step (the full 256-position prefix)
3.01 / 2.51 ms against 19.46 / 18.63 ms (6.5x / 7.4x), a 32-token request 6.4x / 7.3x;
the plans take 4.5 GiB instead of 8.2 GiB. On 100 LibriSpeech test clips of 1 to 4 s
(50 `clean`, 50 `other`; 1,063 decoder steps teacher-forced on the FP32 model's greedy
output) the bf16 build has a KL divergence of 2.6e-4 / 4.4e-4 against the FP32 model,
top-1 agreement 99.8% to 99.9%, 98% to 99% of the transcripts equal to the FP32
model's, word error rate 3.5% to 3.7% against the reference text (FP32: 3.4%) and no
non-finite logit.
