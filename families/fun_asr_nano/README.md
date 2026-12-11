# FunASR Nano

This family builds `FunAudioLLM/Fun-ASR-Nano-2512-hf` at revision
`7ef6cafdc445b5beff0b730cbeb51952c793ca6e` as FP32 TensorRT speech recognition.
Its public `speech_transcription` v1.0 Task accepts finite mono PCM at 16000 Hz, from 400
to 64000 samples (25 ms to four seconds). It supports automatic language prompts
(`auto`) or `zh`, `en`, and `ja`, greedy decoding with up to 224 output tokens, and a
512-position text capacity. The family defaults to English when the optional source language is absent;
use `auto` for an unqualified language prompt. Callers receive decoded text and generated token IDs. Rebuild legacy `transcription` bundles before using the C11 or header-only C++17 Task SDK.

```bash
trtmc transcribe model.bundle --input speech-16khz.wav --max-output-tokens 32 --source-language auto
python -m pytest families/fun_asr_nano/tests --e2e-model fun_asr_nano -q
```

The family owns Kaldi-compatible log-mel/LFR preprocessing, all 70 SAN-M/FSMN
encoder blocks, both adaptor layers, Qwen3 audio-token replacement and full-prefix
generation. The published transcription chat template is represented by exact
language-specific token prefixes and a shared suffix. Decoding joins tokenizer
bytes before replacing incomplete UTF-8 sequences. No text normalization is
applied beyond skipping the tokenizer's special IDs.

The frontend uses an 80-bin Hamming filter bank with 25 ms frames at a 10 ms
stride, stacking seven frames at a stride of six. It repeats edge frames and
pads the TensorRT audio input to 67 LFR frames with an explicit validity mask.
All model GPU computation uses TensorRT operators. The CPU frontend and tokenizer
are family-owned; no runtime Python or remote checkpoint code is required.

FP16, quantization, parallel execution, KV caches, contextual/hotword prompts,
translation, beam search, timestamp output and segmented audio are unsupported.
The reference uses Transformers 5.19.0 with explicit eager attention, FP32, and
full-prefix generation. Tests compare intermediate tensors, native Kaldi/LFR
features, exact generated IDs and decoded text, all three language prompts,
length boundaries, repeat requests, invalid-request recovery and CLI execution.
The speech fixture is test input; plans and validation artifacts are external to
the source branch.

The default benchmark uses `tests/data/utterance.wav`, the two-second excerpt at
frames 24000–55999 of the existing 16 kHz speech fixture. It is the same recorded
input as the first checkpoint test, from the [maintainer recording](../../ASSET_LICENSES.md#maintainer-voice-recording-and-derived-asr-probes), distributed under Apache-2.0.
