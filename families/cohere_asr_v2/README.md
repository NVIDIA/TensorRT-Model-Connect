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
