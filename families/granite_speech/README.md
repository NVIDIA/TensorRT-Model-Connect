# Granite Speech

Speech transcription with IBM Granite Speech (`GraniteSpeechForConditionalGeneration`), validated on
[`ibm-granite/granite-4.0-1b-speech`](https://huggingface.co/ibm-granite/granite-4.0-1b-speech) at revision
`bd87ab862416353633ea431fe49b1614003623c5`.

| | |
|---|---|
| Task | `speech_transcription` |
| Precision | `bf16` (default, the checkpoint's precision) or `fp32` |
| Quantization | `none` (default) or `fp8` (with `bf16`): FP8 projections in the language model, see [Quantization](#quantization) |
| Input | 16 kHz mono float PCM; other rates and channel counts are refused (no resampler) |
| Prompt | the model card's: `USER: <|audio|>can you transcribe the speech into a written format?\n ASSISTANT:` |
| Decoding | greedy, first maximum, until EOS or `max_new_tokens` (Config field, default 200 as in the model card) |
| Context | `max_sequence_length` positions (default 4,096 = `max_position_embeddings`); the prompt, one placeholder per 0.1 s of audio and `max_new_tokens` must fit, so a 4,096-position bundle accepts clips up to 387.6 s with the default 200 new tokens (407.7 s with `max_new_tokens=1`) |

## Structure

- `audio.plan` — waveform (reflect-padded by the runtime) to audio embeddings: the log-mel front end in FP32
  (strided DFT, HTK mel filters, log10, clamp at the clip maximum minus 8, frame stacking), the 16-block Conformer
  encoder (block-local attention with Shaw relative positions, depthwise convolution with folded BatchNorm, the
  mid-layer CTC self-conditioning) and the Q-Former projector (3 queries per 15-frame window).
- `decoder.plan` — the Granite 4.0 1B language model with two profiles, prefill (the whole prompt) and decode (one
  token); the runtime binds every layer's past and present keys and values onto one device cache.
- `runtime/` — `trtmc_model_granite_speech`: request checks, prompt assembly, greedy decoding and byte-level
  detokenisation (special tokens skipped, invalid UTF-8 repaired as the reference tokenizer does).

Refused, because they would load and give a different transcript: LoRA-adapter checkpoints, scaled rotary
embeddings (`rope_scaling`, non-default `rope_parameters`), tied language-model heads, a different feature extractor
or encoder, a Q-Former with text input. `source_language` is refused: the model transcribes the spoken language
without a hint.

## Use

```bash
python -m tensorrt_model_connect build ibm-granite/granite-4.0-1b-speech \
  --revision bd87ab862416353633ea431fe49b1614003623c5 -o granite-speech.bundle --precision bf16
trtmc transcribe granite-speech.bundle --input speech_16k_mono.wav --set max_new_tokens=200
```

## Tests

- CPU: `test_support.py`, `test_config.py` (geometry, refusals, inventory, sample limits), `test_constants.py`
  (front end and index algebra against the official feature extractor and modules), `test_prompt.py` (prompt ids and
  detokenisation against the official tokenizer; needs the cached checkpoint), `tests/cpp/test_runtime.cpp`.
- GPU: `test_graphs.py` (both engines against the Transformers modules on a small random model, FP32 to 1e-4) and
  `test_e2e.py` (build, `trtmc transcribe`, the C and C++ SDK consumers, and the official model in FP32 on the GPU:
  generated ids and transcript identical). Its cases cover BF16 and FP32 bundles, a clip cut at 7.3 s, the clip
  played twice, a 12-token limit and a 1,024-position bundle; on every bundle it also checks that the CLI refuses
  48 kHz and stereo audio, a too-short clip, `source_language`, `max_new_tokens=0` and a request over the capacity.
  The FP8 bundle (`granite-4.0-1b-speech-fp8`, whole clip and clip played twice) is not held to identical ids: the
  official FP32 model, run on the prompt followed by the native ids, must rank every native id within 2.0 logits of
  its top logit and within 0.1 on average (`tests/thresholds/`).
- `test_quantization.py`: weight scales, the committed scale file, the outlier rule, the calibration names, invalid
  scales, other configs and checkpoints, refused requests and a tiny FP8 decoder against BF16 (GPU).

```bash
TRTMC_BINARY=<build>/trtmc TRTMC_RUNTIME_ROOT=<build> TRTMC_NATIVE_BUILD_DIR=<build> \
  python -m pytest families/granite_speech/tests --e2e-model granite_speech -v
```

## Quantization

`quantization=fp8` (with `precision=bf16`) quantizes the language model while the decoder engine is built. No
ModelOpt FP8 checkpoint of this model exists, so the BF16 checkpoint is quantized at build time; quantized weights
are never stored. Unquantized builds are unchanged.

```bash
python -m tensorrt_model_connect build ibm-granite/granite-4.0-1b-speech \
  --revision bd87ab862416353633ea431fe49b1614003623c5 -o granite-speech-fp8.bundle --precision bf16 --quantization fp8
```

Recipe (`quantization.py`): the q, k, v, attention output, gate, up and down projections of the 40 decoder layers are
W8A8 FP8: per-tensor weight scale `amax / 448` computed from the BF16 weight on every build, static per-tensor
activation scale, BF16 Dequantize (the attention of this family is explicit, so the output projection can take an
FP8 input). The activation scales are in `fp8_activation_scales.json`, keyed by the model config and the sum of the
final norm weight (another config or another checkpoint of the same config raises and names the calibration tool).
`calibrate_fp8_scales.py` made them: ModelOpt `FP8_DEFAULT_CFG` (max) on the language model while the BF16 model
transcribes 256 LibriSpeech validation clips (128 clean, 128 other, up to 30 s) and 8 joined clips (six of 120 s, two
of 360 s) with the model card's prompt. An input above 20 times the median of its projection kind stays BF16: the down
projections of layers 4, 15 and 39 (377 to 537 times the median) and the gate/up input of layer 15 (23 times), so
275 of 280 projections are FP8. The audio encoder, the projector, the embedding, the norms and `lm_head` stay BF16.
An already quantized checkpoint is refused.

Measured with TensorRT 11.4.0.106, default bundle (`max_sequence_length` 4096). Full request is `prefill_ms +
decode_ms` of `trtmc transcribe` on the checkpoint's `multilingual_sample.wav` (24.9 s, 270 prompt tokens, 87
generated tokens), median of 7 interleaved runs. Decode is the decoder engine alone for one token at position 370,
with and without a CUDA graph (the runtime enqueues without one), median of 7 interleaved rounds of 100 calls.

| GPU | Bundle | Bundle bytes | Full request ms (x BF16) | Decode ms, no graph (x BF16) | Decode ms, CUDA graph (x BF16) |
|---|---|---|---|---|---|
| B200 | BF16 (default) | 4,645,447,846 | 340.1 | 2.945 | 2.568 |
| B200 | FP8 | 3,280,729,159 (-29%) | 367.5 (0.93x) | 2.983 (0.99x) | 2.488 (1.03x) |
| B300 | BF16 (default) | 4,645,441,718 | 345.4 | 2.985 | 2.481 |
| B300 | FP8 | 3,277,151,159 (-29%) | 345.1 (1.00x) | 2.750 (1.09x) | 2.273 (1.09x) |

FP8 is kept for the 29% smaller bundle at about the same speed: decode is bound by kernel launches, not by weight
reads (one decode step runs about 1,500 engine layers in 2.3 to 3.0 ms; the BF16 projection weights take about
0.4 ms to read), so halving the weights gains little.

Quality: 300 LibriSpeech test clips (150 test-clean, 150 test-other, up to 30 s), 6,515 tokens teacher-forced on the
greedy transcript of the PyTorch BF16 model (Transformers `GraniteSpeechForConditionalGeneration`). KL is
KL(reference || engine) per token, mean / p99. WER: free-running greedy transcripts against the LibriSpeech text
(lower case, punctuation removed); PyTorch BF16 has 2.10% on B200 (1.19% clean, 3.21% other) and 2.04% on B300
(1.19% / 3.09%).

| GPU | Bundle | KL vs PyTorch BF16 | KL vs BF16 engine | Top-1 vs BF16 engine | WER all / clean / other |
|---|---|---|---|---|---|
| B200 | BF16 (default) | 0.00008 / 0.0016 | | | 2.15% / 1.19% / 3.33% |
| B200 | FP8 | 0.00068 / 0.0180 | 0.00066 / 0.0164 | 99.72% | 2.20% / 1.19% / 3.45% |
| B300 | BF16 (default) | 0.00008 / 0.0018 | | | 2.15% / 1.19% / 3.33% |
| B300 | FP8 | 0.00067 / 0.0160 | 0.00069 / 0.0152 | 99.86% | 2.27% / 1.19% / 3.61% |

No non-finite logit, key or value in any quality step, or in greedy decodes of the manifest clip (whole, first 7.3 s,
played twice, 12 tokens), 30 s of white noise, a 20 s full-scale square wave, 10 s of near silence and a 387 s clip
that fills the 4,096-position bundle (3,894 prompt tokens + 200 new), on B200 and B300. TensorRT 11.1.0.106 builds
and runs the FP8 decoder too (family tests; an earlier B200 study measured KL 0.00059 against the BF16 engine).

NVFP4 is not shipped. Measured on the same model (W4A4 with per-16 e4m3 block scales, `weight_scale_2 = amax / (6 x
448)`, a dynamic FP4 activation quantize whose global scale is the FP8 scale divided by 6; the projections that are
not NVFP4 kept the FP8 layout):

| Variant (NVFP4 projections) | Bundle GiB | Full request x BF16, B200 / B300 | KL vs BF16 engine, B200 (x FP8) | WER clean / other, B200 |
|---|---|---|---|---|
| all seven | 2.50 | 0.85x / 0.76x | 0.00676 (10.4x) | 1.48% / 3.53% |
| gate, up, down | 2.66 | 0.92x / 0.88x | 0.00483 (7.4x) | 1.32% / 3.37% |
| gate, up | 2.79 | 0.94x / 0.94x | 0.00360 (5.5x) | 1.29% / 3.21% |

Every layout has 5.4 to 10.4 times the FP8 loss against the BF16 engine (the limit is about 2 times) and none is
faster than FP8. TensorRT note: TensorRT 11.1 and 11.4 fail at run time (shape inference of the FP4 activation
Dequantize) when an NVFP4 decoder is prefilled with more than one token and the prefill profile fixes the past rows to
exactly 0; the study builds used a past range of 0 to 1 and a prompt range up to `max_sequence_length - 1`.
