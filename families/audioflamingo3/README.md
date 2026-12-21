# Audio Flamingo 3

This family builds `nvidia/music-flamingo-hf` (Music Flamingo, `AudioFlamingo3ForConditionalGeneration`) for
`audio_text_to_text`: a text answer about one audio clip and a text prompt. A bundle holds an audio engine (one
30 s window of log-mel features through the Whisper-style encoder, the 2 x average pool and the projector), a
Qwen2 decoder engine with a prefill-chunk profile and a one-token profile that share the weights, the checkpoint's
Slaney mel filter bank, its tokenizer and `runtime.json`. The native runtime splits the audio into 30 s windows,
computes the log-mel features, expands the audio placeholder and renders the chat template as the checkpoint's
`AudioFlamingo3Processor` does. Batch is 1. The default precision is BF16, the checkpoint's; FP32 is also built
and validated.

The [checkpoint license](https://huggingface.co/nvidia/music-flamingo-hf/blob/e560c33247f20e2f735c87ce9adebb8e53befe69/static/NVIDIA-OneWay-Noncommercial-License_22Mar2022-academic.docx)
is the NVIDIA OneWay Noncommercial License (non-commercial research use). This family
contains no checkpoint data: a build downloads the checkpoint from Hugging Face. Bundles built from it embed its
weights (in the engine plans) and its tokenizer, and remain subject to that license.

## Usage

```bash
trtmc build nvidia/music-flamingo-hf -o music-flamingo.bundle
trtmc audioflamingo3 run music-flamingo.bundle --audio song.wav \
  --prompt "Describe this track in full detail - tell me the genre, tempo, and key."
```

The audio must be 16 kHz mono (16-bit or 32-bit PCM, or 32-bit float WAV for the CLI; float samples for the C and
C++ SDK). Decoding is greedy by default; `--temperature`, `--top-k`, `--top-p` and `--seed` select sampling.

## Precision

Weights stay in the build precision (BF16 as stored, or widened to FP32). Matrix products accumulate in FP32;
normalizations, activation functions and the softmax compute in FP32 and round once, as the reference kernels do.
Attention scores and the probability-value product are FP32 products of build-precision values; the probabilities
are rounded to the build precision first, as half-precision attention kernels do. The logits are rounded to the
build precision, as the reference's are.

## Validation

FP32 bundles must reproduce the greedy tokens and the text of the Transformers model run in FP32 with TF32
disabled. BF16 bundles are checked with a teacher-forced near-tie oracle: fed the prompt and the native tokens, the
FP32 reference must rank every native token within a calibrated tolerance of its top logit. In every case the
native text must equal the official decoding of the native tokens. The E2E input is a synthesized song generated
by the test.

## Not supported

- Audio at other sample rates than 16 kHz or with more than one channel (the checkpoint's processor does not
  resample); more than one audio clip per request; text-only requests. Audio longer than 10 minutes is truncated
  to its first 10 minutes, as the processor does.
- FP16 builds, quantized derivatives of the checkpoint, batch sizes above 1, tensor or context parallelism; the
  builder refuses them.
- A `tokenizer.json`, chat template or feature extractor other than the checkpoint's; the builder refuses them.
  Tokenization follows the installed ICU's Unicode tables, so characters added in recent Unicode versions may
  tokenize differently from the reference tokenizer.
- Prompts longer than the bundle capacity (`max_sequence_length`, default the tokenizer's 24,000 tokens, prompt plus
  generated tokens); the runtime refuses them with a message to rebuild with a larger capacity. Each step attends
  over the cached positions only; the capacity sets the cache memory that the runtime reserves when it loads the
  bundle.
