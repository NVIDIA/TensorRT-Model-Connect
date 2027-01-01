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

## FP8 quantization

```bash
trtmc build nvidia/music-flamingo-hf -o music-flamingo-fp8.bundle --quantization fp8
```

No FP8 or NVFP4 checkpoint of `nvidia/music-flamingo-hf` exists, so `--quantization fp8` (BF16 builds only; the
default stays `none`) quantizes the original checkpoint while the decoder engine is built. Nothing derived from the
weights is stored: the FP8 weights and the activation scales are computed on every FP8 build. The bundle has the
same sections, engine inputs and outputs and `runtime.json` as a BF16 bundle.

| Part | Precision |
| --- | --- |
| q, k, v, o, gate, up and down projections of the 28 decoder layers | FP8 (E4M3) weights and activations, per-tensor scales, Dequantize to BF16 |
| `down_proj` of decoder layer 26 | BF16 (its input range is 126 times the median of its kind) |
| Audio encoder, projector, embedding, LM head, norms, attention | BF16 / FP32 as in the BF16 bundle |

Weight scale: `amax(W) / 448`. Activation scale: `amax / 448` of the projection input (the ModelOpt
`FP8_DEFAULT_CFG` max statistic), calibrated during the build: the BF16 Transformers model answers eight requests
on synthesized songs that the family generates (8 s to 45 s, one or two audio windows, 64 greedy tokens each;
`quantization.py`), on the build GPU. Calibration takes about 40 s and needs the Transformers model on the GPU
(about 17 GB) before the engines are built. A projection whose input scale is more than 20 times the median of its
kind stays BF16.

Measured with TensorRT 11.5.0.63, batch 1, the default capacity (24,000 tokens), a 30 s song with the 801-row
describe prompt and 160 generated tokens, engines driven from Python as the runtime feeds them (medians of five
requests):

| GPU | Build | Decoder plan | Audio window | Prefill | Decode step | Request |
| --- | --- | --- | --- | --- | --- | --- |
| B200 | BF16 (default) | 14,550 MiB | 8.8 ms | 31.8 ms | 4.73 ms | 797 ms |
| B200 | FP8 | 8,402 MiB | 8.9 ms | 27.4 ms | 3.93 ms | 664 ms (1.20x) |
| B300 | BF16 (default) | 14,550 MiB | 8.8 ms | 30.2 ms | 4.68 ms | 788 ms |
| B300 | FP8 | 8,402 MiB | 9.0 ms | 26.8 ms | 3.94 ms | 665 ms (1.18x) |

Quality: teacher-forced on the greedy answers of the Transformers model in FP32 (TF32 off) to 15 held-out requests
(4 synthesized songs that differ from the calibration songs, the E2E song at 12 s, 40 s and 60 s, 2 speech clips
and 6 Creative Commons music clips of 30 s and 60 s from MTG-Jamendo; 989 tokens), KL(FP32 model || engine) per
token and top-1 agreement:

| Engine | KL, B200 / B300 | Top-1, B200 / B300 | Non-finite values |
| --- | --- | --- | --- |
| Transformers model in BF16 | 0.00066 / 0.00066 | 97.9% / 98.1% | none |
| BF16 bundle (default) | 0.00063 / 0.00068 | 97.5% / 97.7% | none |
| FP8 bundle | 0.0045 / 0.0043 | 96.7% / 97.0% | none |
| FP8, activation scales x0.3 | 0.21 (B200) | 82.6% | none |
| FP8, activation scales x0.1 | 6.9 (B200) | 9.5% | none |

The FP8 E2E cases (`tests/manifests/music-flamingo-fp8.json`) check the native answers with the near-tie oracle
(tolerance 1.5 logits; measured at most 0.56) and require the bundle's plans, teacher-forced on the FP32 model's
greedy answer, to keep the mean KL at most 0.025 (12 s song, 160 tokens; measured 0.0038 to 0.0043) and 0.015
(40 s song; measured 0.0006 to 0.0022). Builds with activation scales x0.3 and x0.1 fail them.

NVFP4 was measured and is not offered: with NVFP4 gate and up projections (the rest FP8) the request is 1.09x
(B200) and 1.04x (B300) the speed of FP8, but the KL is 0.020 / 0.019 (4.4 to 4.6 times FP8's); with NVFP4 gate,
up and down 1.07x / 1.00x at KL 0.028 / 0.028 (6.2 to 6.5 times). FP8 weight-only (W8A16) has KL 0.0022 but is
0.75x the speed of BF16 on B200 (the weights are dequantized by separate kernels).

## Not supported

- Audio at other sample rates than 16 kHz or with more than one channel (the checkpoint's processor does not
  resample); more than one audio clip per request; text-only requests. Audio longer than 10 minutes is truncated
  to its first 10 minutes, as the processor does.
- FP16 builds, NVFP4, FP8 with FP32 builds, quantized derivatives of the checkpoint (FP8 quantizes the original
  checkpoint while building), batch sizes above 1, tensor or context parallelism; the builder refuses them.
- A `tokenizer.json`, chat template or feature extractor other than the checkpoint's; the builder refuses them.
  Tokenization follows the installed ICU's Unicode tables, so characters added in recent Unicode versions may
  tokenize differently from the reference tokenizer.
- Prompts longer than the bundle capacity (`max_sequence_length`, default the tokenizer's 24,000 tokens, prompt plus
  generated tokens); the runtime refuses them with a message to rebuild with a larger capacity. Each step attends
  over the cached positions only; the capacity sets the cache memory that the runtime reserves when it loads the
  bundle.
