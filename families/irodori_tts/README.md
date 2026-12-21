# Irodori-TTS (`irodori_tts`)

Pure-TensorRT `text_to_speech` family for [`Aratako/Irodori-TTS-v5-Small`](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)
(Japanese/multilingual Rectified-Flow Diffusion Transformer with ModernBERT-ja-310m text and caption
encoders, tag-aware Duration Predictor, and `Aratako/Semantic-DACVAE-Japanese-32dim` 48 kHz mono
audio decoder).

## Supported variants

| Precision | Quantization | Task | Status |
| --- | --- | --- | --- |
| `fp32` | none | `text_to_speech` | `supported` |

## Bundle sections

- `runtime.json`: model geometry, token IDs, and scope-tag pairs.
- `tokenizer.json`: SentencePiece Unigram tokenizer (102,414 tokens including 14 V5 scope tags).
- `bracket_codes.bin`: per-token bracket bitmask table (`int8[102414]`) for `[...]` duration pooling.
- `duration_unit_head.bin`: FP32 `unit_out_norm` + `unit_out_proj` weights for pooled bracket spans.
- `text_encoder.plan`: 25-layer ModernBERT-ja-310m backbone + condition projector + `text_norm`.
- `caption_encoder.plan`: 25-layer ModernBERT-ja-310m backbone shared by voice and style heads.
- `duration_predictor.plan`: 3-layer AdaRN-Zero SwiGLU predictor returning hidden states, token logits, and scope log-rates.
- `context_proj.plan`: per-layer text/voice/style key-value projections with per-head `k_norm`.
- `dit.plan`: 12-layer RF-DiT with `LowRankAdaLN`, half-head interleaved RoPE `JointAttention`, and SwiGLU.
- `dacvae_decoder.plan`: folded weight-norm `quantizer.out_proj` + 4-stage Snake1d/ConvTranspose1d decoder + unwatermarked mono output head (48 kHz, hop length 1920).

## Runtime options (`ConfigView`)

- `voice_caption` (string, default `""`): optional voice description caption.
- `style_caption` (string, default `""`): optional style description caption.
- `seed` (int64, default `0`): deterministic `splitmix64` Box-Muller initial noise seed (`[0, 4294967295]`).
- `num_steps` (int64, default `40`): Euler RF steps (`[1, 200]`).
- `seconds` (float64, default `0.0`): `0.0` uses the Duration Predictor; `> 0` sets manual duration.
- `duration_scale` (float64, default `1.0`): duration multiplier (`(0, 10]`).
- `cfg_scale_text` (float64, default `3.0`), `cfg_scale_voice` (default `3.0`), `cfg_scale_style` (default `5.0`), `cfg_scale_tag` (default `5.0`).
- `cfg_min_t` (default `0.5`), `cfg_max_t` (default `1.0`), `cfg_min_t_voice` (default `0.7`), `cfg_min_t_style` (default `0.7`), `cfg_min_t_tag` (default `0.7`).
- `trim_tail` (bool, default `true`): trims trailing flat latent silence with `find_flattening_point`.

## Usage and licensing notes

- Upstream model weights ([`Aratako/Irodori-TTS-v5-Small`](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)) and the external DACVAE codec ([`Aratako/Semantic-DACVAE-Japanese-32dim`](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim), derived from Meta's Apache-2.0 `dacvae`) are MIT-licensed; see `families/irodori_tts/NOTICE` and the upstream model card for ethical-use and watermarking notes (the built `dacvae_decoder.plan` exports the unwatermarked mono output head).
- Like all TensorRT-Model-Connect families, `trtmc_create_family` loads caller-trusted `.trtmc` bundles through `trtmc::BundleReader` and `trtmc::FamilyContext::backend`, validating `runtime.json`, `tokenizer.json`, binary tables, and all TensorRT engine bindings and profiles at load time.
- For offline E2E validation, `TRTMC_IRODORI_TTS_MODEL_DIR` (the standard `tools/community_gpu_ci.py` external-files staging directory) may point to a local directory containing the exact pinned `model.safetensors`, `architecture.svg`, `tokenizer/tokenizer.json`, `tokenizer/tokenizer_config.json`, and `weights.pth` assets.
