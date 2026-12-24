# Cohere ASR v2 (`cohere_asr_v2`)

Family-owned TensorRT support for `CohereLabs/cohere-transcribe-2.0`
(`CohereAsrV2ForConditionalGeneration`) on the `speech_transcription` task.

## Architecture

- **Frontend (C++ runtime)**: deterministic 16 kHz mono PCM preprocessing with energy-based
  long-audio chunking (`max_audio_clip_s = 35.0`, `overlap_chunk_second = 5.0`), preemphasis
  (`0.97`), symmetric 400-sample Hann window, 512-point zero-padded STFT (`hop = 160`), Slaney
  128-bin mel filterbank, `log(x + 2^-24)`, and per-feature Bessel-corrected normalization over
  valid frames (`N // 160`).
- **Encoder engine (`encoder.plan`)**: 8x stride-2 Conv2D subsampler with per-conv length masking,
  48 Macaron Conformer blocks (SwiGLU FFNs with 0.5 residual scale, bidirectional self-attention
  with per-head QK RMSNorm + RoPE, depthwise Conv1D k=9 + eval-folded BatchNorm1d + GLU/SiLU),
  final RMSNorm, multi-modal linear projector (`1280 -> 1024`), and precomputation of all 8 decoder
  layers' cross-attention K/V states (`cross_k`, `cross_v`).
- **Decoder engine (`decoder.plan`)**: tied 16,384-piece SentencePiece BPE embeddings, 8 Transformer
  decoder layers (grouped-query causal self-attention with per-head QK RMSNorm + RoPE and static
  time-major KV cache, multi-head cross-attention with QK RMSNorm over precomputed `cross_k`/
  `cross_v`, SwiGLU MLP), final RMSNorm, and tied last-token LM head (`FP32` logits).
- **Text decoding**: 6-token decoder prompt supporting all 14 checkpoint languages (`ar`, `de`,
  `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`) plus omitted
  `source_language` (`<|unklang|>` auto-detection), `transcript_mode` (`verbatim` / `clean`),
  SentencePiece BPE + `<0xNN>` `ByteFallback` UTF-8 decoding, and CJK/kana-aware chunk reassembly.
- **Scope**: transcription only (`aux_ctc` alignment/word-timestamp heads are outside the
  `speech_transcription` `TextResult` contract; `timestamps=true` is rejected).
- **Trust boundary**: like all TensorRT-Model-Connect family plugins, `trtmc_create_family`
  deserializes `encoder.plan` and `decoder.plan` through `IBackend::create_module` from a
  caller-trusted `.bundle` opened by `core/runtime`.

## Quantization

`--quantization fp8` (with the default `bf16`) quantizes the original checkpoint at build time; FP8
weights are never stored. In every Conformer block the gate, up and down projections of both
feed-forward modules, the query, key, value and output projections of the self-attention and the two
pointwise convolutions of the convolution module (built as matrix products), the cross-attention key
and value projections over the encoder output, and in every decoder layer the self-attention query,
key, value and output projections, the cross-attention query and output projections and the MLP get
per-tensor FP8 weights (amax / 448, floor 2^-24) and static activation scales from
`fp8_activation_scales.json`, calibrated with ModelOpt `FP8_DEFAULT_CFG` (max) on 128 LibriSpeech
`clean` validation clips transcribed by the Transformers model (`calibrate_fp8_scales.py`). Six
down projections whose input scale is more than 20 times the median of their kind stay bf16
(`null` in the table), so 658 of 664 projections are FP8. Each product is `Quantize -> Dequantize`
in bf16, then the bias is added. The subsampler and its output linear, the depthwise convolution,
the norms, the attention products, the encoder bridge, the embedding and the tied LM head are not
quantized. The default stays `--quantization none`.

| Build (TensorRT 11.5, batch 1) | Plans (encoder + decoder) | Request, 5 / 10 / 19 / 23 s clip, B200 | Request, same clips, B300 |
|---|---|---|---|
| bf16 (default) | 3815 + 324 MiB | 39.4 / 73.3 / 168.5 / 169.8 ms | 56.1 / 101.5 / 211.4 / 223.5 ms |
| bf16 + FP8 | 1960 + 216 MiB | 38.7 / 73.3 / 165.6 / 166.5 ms (1.00x to 1.02x) | 56.5 / 104.3 / 220.9 / 230.1 ms (0.96x to 0.99x) |

A request is the native runtime's `decode_ms` (front end, encoder, 6-token prompt and one decoder step
per token). At batch 1 both engines are bound by kernel launches (about 1,560 encoder and 320 decoder
kernels), not by weight reads, so FP8 changes the time little: encoder alone 1.02x to 1.08x (B200) and
1.06x to 1.10x (B300), one decoder step 0.99x to 1.08x. The gain is the 47% smaller bundle.

Word error rate on 100 `clean` and 100 `other` LibriSpeech test clips of at most 30 s (calibration used
the validation split): Transformers bf16 1.43 % / 4.28 %, bf16 engine 1.43 % / 4.28 %, FP8 engine
1.43 % / 4.22 % (B200; B300 1.48 % / 4.22 %); 97 % of the FP8 transcripts equal the Transformers ones
(bf16 engine: 98 %). The teacher-forced KL of the FP8 engines against Transformers bf16 is 0.00002
to 0.0005 on five test clips (bf16 engine: at most 0.00003). No build gives a non-finite logit on
these clips.
