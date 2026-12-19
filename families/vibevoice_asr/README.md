# VibeVoice-ASR

This family builds `microsoft/VibeVoice-ASR` at revision
`d0c9efdb8d614685062c04425d91e01b6f37d944` (MIT) in its original checkpoint
layout (`architectures: [VibeVoiceForASRTraining]`) and serves the public
`SpeechTranscription` Task, one request at a time, on one GPU, at the
checkpoint's native BF16.

The bundle holds two engines: the acoustic and semantic sigma-VAE encoders with
their speech connectors, and a Qwen2 decoder with a TensorRT native KV cache.
The checkpoint ships no tokenizer; the build uses the checkpoint's own when it
ships `tokenizer_config.json` and otherwise the `Qwen/Qwen2.5-7B` tokenizer the
official demo passes to the processor (whose own default, Qwen2.5-1.5B, has the
same vocabulary), at revision `d149729398750b98c0af14eb82c78cfe92750796`. The
build reads it from the local Hugging Face cache and does not download it; fetch
it once with
`hf download Qwen/Qwen2.5-7B tokenizer.json tokenizer_config.json --revision d149729398750b98c0af14eb82c78cfe92750796`.

## Behaviour

- Input: interleaved PCM at any sample rate (default 24 kHz), downmixed to mono,
  resampled to 24 kHz and loudness-normalized like the official processor. Audio
  of any length is encoded exactly within the sequence budget below. A partial
  last frame is padded per strided layer, as the original code does; the
  transformers implementation pads the waveform instead, so its last frame can
  differ.
- Sequence budget: the bundle's `max_sequence_length` (default 65,536 tokens; a
  multiple of 512) holds the whole sequence: about 60 tokens of system and user
  text plus `context_info`, one speech token per 3,200 samples at 24 kHz (7.5
  per second, 27,000 for 60 minutes), and the generated transcript. A request
  whose prompt does not fit, or whose prompt plus `max_output_tokens` does not,
  is rejected before any audio processing, with the lengths in tokens.
  Generation stops at the end of text, at `max_output_tokens`, or, without
  `max_output_tokens`, when prompt and output fill the sequence. Size the bundle
  for the prompt plus the transcript you expect: 60 minutes leave about 38,000
  output tokens at the default, and the LibriSpeech test clip needs about 4.3
  output tokens per second of speech, JSON included.
- Output: `text` is the segment contents joined by spaces; `segments` carry the
  start and end seconds of each segment that has both (a segment without them
  is in `text` only). Speaker ids have no field in the shared
  result: `raw_output=true` returns the model's JSON segment list instead. When
  generation stops at `max_output_tokens` or the sequence limit before the model
  closes the list, the transcript is partial: `raw_output=true` returns the
  decoded prefix as it is, which is not valid JSON (a character cut off at the
  end becomes U+FFFD), and the default output keeps the segments that were
  complete (with none, `text` is that prefix).
- Config: `max_output_tokens` (default: until end of text or a full sequence;
  a value must fit in the sequence with the prompt),
  `context_info` (hotwords or background text, as the official `context_info`),
  `raw_output`. `source_language` and `--kv-cache-size` are rejected.
- Tokenization reproduces Qwen2.5's `tokenizer.json` layout: NFC, its Split
  pattern with the Unicode letter and number classes of the installed ICU
  library, and byte-level BPE. The build rejects a tokenizer with any other
  layout or with a setting that changes the ids (for example truncation, a
  post-processor that adds tokens, or `split_special_tokens` in
  `tokenizer_config.json`), and the runtime rejects such a `tokenizer.json` at
  load. Text that is not valid UTF-8 is rejected.
- The acoustic latent is the sigma-VAE mean. The official model adds random
  noise to it on every call, and so does the transformers implementation; the
  E2E reference removes the noise with `vae_std = 0`.

```sh
trtmc transcribe vibevoice-asr.bundle --runtime-root build --input speech.wav \
  --set context_info="Speakers: Ada, Grace" --set raw_output=true
```

## Quantization

`quantization="fp8"` (the default stays `none`) quantizes the original checkpoint while the decoder engine is
built (`quantization.py`); FP8 weights are never stored. No FP8 or NVFP4 checkpoint of this model exists. As in
the public audio-LLM recipes, only the language model is quantized:

| Part | Precision |
|---|---|
| q, k, v, o, gate, up and down projections of the 28 decoder layers | FP8 W8A8: weight scale `amax / 448`, static input scale |
| acoustic and semantic encoders, speech connectors, embeddings, output head, norms | BF16 |

The q, k and v weights of a layer share one weight scale, the largest of the three. With a separate weight scale
each, TensorRT 11.4 builds a wrong decoder (teacher-forced KL 12 to the BF16 model, every transcript wrong); with
the shared scale, or with only the o and MLP projections in FP8, the decoder matches the BF16 one.

The input scales in `fp8_activation_scales.json` come from the ModelOpt `FP8_DEFAULT_CFG` statistic
(`max(abs(input)) / 448`) over 128 LibriSpeech validation-clean clips transcribed greedily by the
transformers implementation (`calibrate_scales.py`); no scale is above 20 times the median of its kind, so every projection is
quantized. The file is keyed by the decoder config and the first values of the final norm weight; other
checkpoints raise. The fused gate/up kernel is turned off.

TensorRT 11.4, 65,536-row bundles (the default), decode step under a CUDA graph at cache row 1,000 and a
256-row prompt chunk (medians of 5 interleaved rounds):

| GPU | Decode BF16 / FP8 | Prompt chunk | Decoder plan |
|---|---|---|---|
| B200 | 9.33 / 8.51 ms (1.10x) | 200.7 / 199.5 ms | 14.2 / 8.2 GiB |
| B300 | 9.26 / 8.43 ms (1.10x) | 195.0 / 193.7 ms | 14.2 / 8.2 GiB |

The prompt chunk and most of the decode step are attention over all 65,536 cache rows, which FP8 does not
change. On 40 LibriSpeech test-clean clips (none used for calibration) the FP8 decoder, fed the speech rows of the
transformers model, transcribes every clip as the transformers BF16 model does (word error rate 2.3%, like the
BF16 bundle); teacher-forced along the transformers transcripts the mean KL divergence is 0.00037 with 99.8%
top-1 agreement (BF16 bundle: 0.00006 and 99.9%). No non-finite logit occurred in these runs or in a noise and a
silence clip decoded for 1,500 tokens, on B200 and B300.

NVFP4 (block 16, `add_dynamic_quantize`, input scale = FP8 input scale / 6) was measured on B200 and B300 and is
not used: with the MLP in NVFP4 the decode step is 1.02x to 1.03x faster than FP8 at 5.0 times the FP8 KL
(word error rate 2.8%); with all projections in NVFP4 it is 1.01x to 1.02x faster at 8.1 times the FP8 KL.

## Validation

The E2E compares the native runtime with the transformers implementation of the
model, which first shipped in transformers 5.3.0 (`tests/reference-source.json`)
while the repository pins 5.2.0. `tests/transformers_reference.py` runs it in a
child interpreter that imports transformers from a checkout of that source and
everything else from the current environment, on `microsoft/VibeVoice-ASR-HF`,
Microsoft's release of the same weights in the transformers layout (every tensor
equals the original checkpoint's), with the sigma-VAE mean:

```sh
git clone --branch v5.3.0 --depth 1 https://github.com/huggingface/transformers /path/to/transformers
export TRTMC_REFERENCE_SOURCE_DIR=/path/to/transformers
TRTMC_BINARY=build/trtmc TRTMC_RUNTIME_ROOT=build TRTMC_NATIVE_BUILD_DIR=build \
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/vibevoice_asr/tests/test_e2e.py --e2e-model vibevoice_asr -v
```

The three pinned Hugging Face snapshots must be cached: the checkpoint and the
manifest's `hf_dependencies` (the tokenizer the build uses and the reference
weights). `TRTMC_VIBEVOICE_ASR_MODEL_DIR`, when set, must hold the pinned
checkpoint, because the reference always loads the pinned weights;
`TRTMC_VIBEVOICE_ASR_REFERENCE_PYTHON` selects another interpreter for the
reference. `test_e2e.py` documents the oracles.
