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
segmentation and sharding are outside this profile.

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

## Quantization

`--quantization fp8` (bf16 builds; the default stays `none`) quantizes the original
checkpoint while the text engine is built (`quantization.py`); FP8 weights are never
stored. No FP8 or NVFP4 checkpoint of this model exists. Only the decoder is quantized:

| Part | Precision |
|---|---|
| q, k, v, gate, up and down projections of the 40 decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| gate, up and down of layer 15, `down_proj` of layers 4 and 39 (input scale more than 20 times the median of its kind) | bf16 |
| `o_proj` (FP8 measured on B200: no step-time gain) | bf16 |
| audio encoder, projector, embedding, head, norms | bf16 |

The input scales in `fp8_activation_scales.json` come from ModelOpt `FP8_DEFAULT_CFG`
max calibration over 128 LibriSpeech `clean/validation` clips of 1 to 4 s, padded to the
4.16 s profile, each transcribed greedily by the FP32 Transformers model
(`calibrate_fp8_scales.py`). The file is keyed by the decoder config; other
checkpoints raise. The FP8 Dequantize writes bf16.

TensorRT 11.5, GPU time, FP8 against bf16 (B200 / B300): text engine step 2.72 / 2.30 ms
against 3.02 / 2.54 ms (1.11x / 1.10x), a 32-token request 1.10x / 1.10x, text plan
2.3 GiB instead of 3.4 GiB. On 60 LibriSpeech test clips (30 `clean`, 30 `other`),
against the FP32 Transformers model: KL 5.0e-3 / 4.8e-3 (bf16: 1.4e-4 / 1.9e-4), top-1
99.5% / 99.8%, 95% / 98% of the transcripts equal, word error rate 3.4% / 4.0% against
the reference text (bf16: 4.0%, FP32: 3.8%), no non-finite logit. The FP8 E2E case
bounds the greedy logit gap like the bf16 case. NVFP4 was not measured: the FP8 gain
is about 10%.
