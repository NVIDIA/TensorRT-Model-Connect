# VibeVoice text-to-speech

This family builds `microsoft/VibeVoice-1.5B` (`VibeVoiceForConditionalGeneration`, the original Microsoft
checkpoint layout) for the `text_to_speech` Task. It synthesizes 24 kHz mono speech for one or more speakers,
optionally cloning each speaker's voice from a reference recording. The converted Transformers layout
(`vibevoice/VibeVoice-1.5B-hf`) uses different weight and config names and is not claimed.

## What runs where

The checkpoint holds four towers: a Qwen2.5-1.5B decoder, a sigma-VAE acoustic tokenizer (encoder and decoder,
3200x downsampling to 7.5 frames per second), a semantic tokenizer encoder, and a diffusion head that predicts
one 64-dimensional acoustic latent per frame. The bundle has five engines:

| Engine | Graph |
|---|---|
| `lm.plan` | Qwen2 decoder, prefill and decode profiles over a runtime-owned KV cache; returns the last hidden row, the four control-token logits and the vocabulary log-normalizer |
| `embed.plan` | token embedding gather |
| `diffusion_head.plan` | one v-prediction for the conditional and unconditional LM states |
| `feedback.plan` | one frame: latent -> acoustic decoder (3200 samples) -> semantic encoder -> next LM input embedding; every causal convolution carries its state across frames in one flat tensor |
| `voice_encoder.plan` | voice-prompt audio -> acoustic latents (with the sigma-VAE sampling noise) -> LM input embeddings |

The runtime tokenizes the prompt (Qwen2.5 byte-level BPE), runs the generation loop and the multistep
DPM-Solver++ on the host, and returns float32 PCM. Generation follows Transformers' `VibeVoiceForConditionalGeneration.generate`
(5.22.2) with its released generation config: control tokens chosen greedily among `<|endoftext|>`,
`<|vision_start|>`, `<|vision_end|>` and `<|vision_pad|>`; classifier-free guidance 1.3 on the diffusion head and,
as Transformers also applies it because the guidance scale is set, on the control-token log-probabilities
(a third LM sequence of raw token ids); 10 DPM-Solver++ steps (`squaredcos_cap_v2`, v-prediction).

## Input text

`text` is either plain text, spoken by speaker 0, or a script whose every non-empty line reads
`Speaker <id>: <text>`. Ids written from 1 (`Speaker 1`, `Speaker 2`) are renumbered from 0, as the model's
original script parser does. A script mixing speaker lines and other lines is refused, as is text containing a
tokenizer special token. The model speaks English and Chinese and has no language control: a request that
states a `language` is refused.

## Configuration

| Field | Type | Default | Meaning |
|---|---|---|---|
| `seed` | int | 0 | seed of the diffusion noise and the voice-prompt sampling noise |
| `max_new_tokens` | int | until the model stops or the cache is full | most generated tokens (speech frames and control tokens) |
| `cfg_scale` | float | 1.3 | classifier-free guidance scale (diffusion head and control tokens) |
| `diffusion_steps` | int | 10 | DPM-Solver++ steps per frame |
| `voice_prompts` | list of paths | empty | 24 kHz mono WAV files (16/24/32-bit PCM or 32-bit float), the voice of speaker 0, 1, ... in order; at most 60 s each |

```sh
trtmc generate-audio vibevoice.bundle --prompt $'Speaker 1: Hello there.\nSpeaker 2: Hi!' \
    --output out.wav --seed 7 --set 'voice_prompts=["alice.wav", "frank.wav"]'
```

`max_sequence_length` at build time sets the positions each sequence may hold (prompt plus generated tokens;
default 16384, from 64 to 65536); each extra second of speech takes 7.5 positions. `precision=bf16` (default, the
checkpoint's type) or `precision=fp32`. TensorRT has no bfloat16 deconvolution, so the acoustic decoder's
transposed convolutions run in float32 inside the bfloat16 feedback engine (bfloat16 inputs and weights, float32
sums, one rounding back).

## Noise and reproducibility

The diffusion and voice-prompt noise come from a fully specified stream (`runtime/noise.h`: SplitMix64 and a
double-precision Box-Muller transform) seeded by `seed`, drawn in this order: for each voice prompt one scale
draw and `frames x 64` latent draws (frame-major), then 64 draws per generated frame. The E2E feeds the
Transformers reference the same draws, so both sides synthesize from identical noise. In bfloat16 bundles the
host rounds every value the reference holds in bfloat16 where the reference rounds it.

## Quantization

`quantization="fp8"` (on top of `precision=bf16`; the default stays `none`) quantizes the original checkpoint while
the engines are built (`quantization.py`); FP8 weights are never stored. No FP8 or NVFP4 checkpoint of this model
exists.

| Part | Precision |
|---|---|
| q, k, v, o, gate, up and down projections of the 28 decoder layers (`lm.plan`) | FP8 W8A8: weight scale `amax / 448`, static input scale |
| gate, up and down projections of the 4 diffusion-head layers (`diffusion_head.plan`) | FP8 W8A8 |
| down projections of decoder layers 1, 2, 26 and 27 | BF16 (input scale more than 20 times the median of its kind) |
| embeddings, control-token head, norms, attention, diffusion-head conditioning and final layer, acoustic and semantic tokenizers, connectors | BF16 (attention keeps its float32 math) |

The q, k and v weights of a layer share one weight scale, the largest of the three (TensorRT builds a wrong
decoder with separate scales, see `families/vibevoice_asr`). The input scales in `fp8_activation_scales.json`
come from the ModelOpt `FP8_DEFAULT_CFG` statistic (`max(abs(input)) / 448`) over 72 scripts (48 single-speaker,
16 two-speaker, 8 voice-cloning; 5,837 generated frames) taken from the CNN/DailyMail validation highlights and
synthesized by the Transformers model in bfloat16 (`calibrate_scales.py`). The file is keyed by the model config
and the first values of the final norm weight; other checkpoints raise. The fused gate/up kernel is turned off.

TensorRT 11.5, 4,096-position bundles, `trtmc generate-audio` inference time per generated frame (median of 3
rounds, a one-speaker and a two-speaker script of 70 to 95 frames; two runs per GPU on different nodes):

| GPU | BF16 | FP8 | FP8 / BF16 speed |
|---|---|---|---|
| B200 | 11.56 to 13.60 ms | 10.13 to 12.22 ms | 1.11x to 1.15x |
| B300 | 11.86 to 12.40 ms | 12.34 to 12.42 ms | 0.96x to 1.00x |

Each frame runs three decoder steps, ten diffusion-head calls with a host step between them, and one feedback
step. FP8 makes the decoder step 1.11x to 1.21x faster (decode at cache row 300: 2.37 / 1.96 ms on B200, 2.16 / 1.95
ms on B300) and the diffusion-head call 1.06x to 1.34x faster, but on B300 the host work and launches between these
small engines use up the gain. The decoder plan shrinks from 2,970 to 1,780 MiB, the diffusion-head plan from 236
to 155 MiB, the bundle from 5,645 to 4,374 MiB (-22%).

Quality, with the Transformers BF16 generation as reference: teacher-forced along its inputs (16 scripts not used
for calibration), the FP8 decoder's last hidden state has a mean relative error of 0.075 (BF16 bundle: 0.014) and
the FP8 diffusion head's prediction a mean SNR of 29.9 dB (BF16 bundle: 44.2 dB). Generation is sampled, so FP8
and BF16 audio part after a few frames, as BF16 audio does from float32 audio. Whisper large-v3-turbo transcripts
of the native audio, word edit distance to the script (36 scripts not used for calibration, 3 seeds each; a run
above 0.5 lost or repeated part of the script, which the sampled BF16 bundle also does):

| GPU | BF16 bundle: mean / median, runs above 0.5 | FP8 bundle |
|---|---|---|
| B200 | 0.048 / 0.033, 0 of 108 | 0.051 / 0.032, 0 of 108 |
| B300 | 0.101 / 0.032, 3 of 108 | 0.057 / 0.030, 2 of 108 |

No non-finite sample occurred in these runs on B200 and B300.

## Validation

`tests/test_engine_parity.py` compares every engine with the Transformers modules on a small random checkpoint
in the original layout (float32). `tests/cpp/test_host.cpp` checks the host side against
`tests/data/host_fixtures.json` (diffusers' scheduler in float32 and in bfloat16 on CUDA, the noise stream, script
parsing, prompt rendering; with `VIBEVOICE_TOKENIZER_JSON` also the token ids of the reference tokenizer);
`tests/test_host_fixtures.py` keeps the fixtures current. `tests/test_e2e.py` builds the bundle, synthesizes with
the native CLI, runs the reference with the injected noise and transcribes the native audio with
`openai/whisper-large-v3-turbo`. Float32 cases must match the reference frame count and each of the first 12
frames (60 dB or more). Bfloat16 cases run the official synthesis in bfloat16 and in float32: the native output
must match the first 4 frames of the official bfloat16 one (20 dB or more), may drift from the float32 one at most
6 dB more than the official bfloat16 one does, and its length must lie within a factor of 1.25 of the span of the
two official lengths (the official bfloat16 length itself moves with the GPU). The FP8 case keeps the length,
loudness and transcript checks; its audio parts from the reference after a few frames, so instead of the audio
SNR the test replays the reference's decoder inputs (the conditional sequence) and diffusion-head inputs through
`lm.plan` and `diffusion_head.plan`: the mean relative error of the last hidden row must be at most 0.12 and the
mean SNR of the head prediction at least 26 dB. The transcript of every case must
be within a word edit distance of 0.2 of its script; the C and C++ SDK consumers (`tests/sdk_consumer.c`,
`tests/sdk_consumer.cpp`) then synthesize from the same bundle. The voice-cloning case clones a voice the family
synthesized itself, so no third-party recording is needed. The float32 long-prompt case (582 prompt tokens, two
prefill chunks) stops at `max_new_tokens` before its script ends, so its transcript is compared with the
reference's instead.

## Intended use

The [model card](https://huggingface.co/microsoft/VibeVoice-1.5B) releases VibeVoice-1.5B for research use and
lists out-of-scope uses: voice impersonation without the speaker's consent, disinformation or impersonation, and
real-time voice conversion. This family follows that scope; voice cloning (`voice_prompts`) is meant for voices
whose owners agreed to it.

The model card also states that Microsoft's own releases add an audible disclaimer and an imperceptible watermark
to synthesized audio. Neither is part of the checkpoint or of the Transformers generation this family follows:
the family adds no disclaimer and no watermark, and returns the model's audio unchanged. Applications that publish
generated speech are responsible for disclosing it.
