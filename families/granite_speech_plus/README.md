# Granite Speech Plus

This family owns `ibm-granite/granite-speech-4.1-2b-plus`, revision
`e69efe37f97b6283c61f5a8dadda2b3eb67765d6`, through the public `speech_transcription` Task
and `trtmc transcribe`.

Rebuild older `transcription` bundles for the C11 and C++17 Task SDKs.

The FP32 first profile accepts exactly 4.16 seconds of mono audio at 16 kHz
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
