# FunASR Nano

This family builds `FunAudioLLM/Fun-ASR-Nano-2512-hf` at revision
`7ef6cafdc445b5beff0b730cbeb51952c793ca6e` as bf16 (default) or FP32 TensorRT speech
recognition.
Its native `ITranscription` Task accepts finite mono PCM at 16000 Hz, from 400
to 64000 samples (25 ms to four seconds). It supports automatic language prompts
(`auto`) or `zh`, `en`, and `ja`, greedy decoding with up to 224 output tokens, and a
512-position text capacity. The shared transcription API defaults to English;
use `auto` for an unqualified language prompt.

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
features, generated IDs and decoded text (exact for FP32 bundles, within a logit
margin of the FP32 model's greedy choice for bf16 bundles), all three language
prompts, length boundaries, repeat requests, invalid-request recovery and CLI
execution.
The speech fixture is test input; plans and validation artifacts are external to
the source branch.

## Precision

The checkpoint is stored in bf16, and bf16 is the default (`--precision bf16`);
`--precision fp32` builds the FP32 engines, which match the FP32 Transformers model
token for token. The bf16 engines keep the LayerNorm and RMS-norm statistics, the audio
position encoding and every engine input and output in FP32, so the runtime and
`runtime.json` are the same for both precisions.

TensorRT 11.5, GPU time, bf16 against FP32 (B200 / B300): audio engine 2.64 / 2.50 ms
against 9.60 / 9.54 ms (3.6x / 3.8x), text engine step (the full 512-position prefix)
2.20 / 1.99 ms against 13.60 / 13.03 ms (6.2x / 6.5x), a 32-token request 6.1x / 6.4x;
the plans take 1.6 / 1.8 GiB instead of 3.1 GiB. On 100 LibriSpeech test clips of 1 to
4 s (50 `clean`, 50 `other`; 1,244 decoder steps teacher-forced on the FP32 model's
greedy output) the bf16 build has a KL divergence of 1.0e-4 against the FP32 model,
top-1 agreement 99.8%, 97% to 98% of the transcripts equal to the FP32 model's, word
error rate 5.1% to 5.2% against the reference text (FP32: 5.2%) and no non-finite logit.
