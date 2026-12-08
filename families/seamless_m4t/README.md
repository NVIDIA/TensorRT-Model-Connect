# SeamlessM4T text translation

This family owns the text-to-text path of
`facebook/hf-seamless-m4t-medium` at revision
`ecf60d4df63baaac3f82ae6a7ad7adcb19dcb26c`. The `text_generation` Task runs
FP32 TensorRT engines for the 12-layer text encoder and 12-layer translation
decoder, with the published tied vocabulary projection, scaled embeddings,
sinusoidal positions, attention and ReLU feed-forward networks.

The profile supports one plain UTF-8 source string, up to 256 source tokens
including its language token and EOS, and 1–128 greedy output tokens. Native
requests default to English-to-French translation. Set
`TextGenerationConfig.source_language_token_id` and `forced_bos_token_id` to
select another published source and target language. The target field supplies
the translation language in the decoder prefix. Returned token IDs contain only
newly generated tokens, including EOS when reached. The initial decoder EOS and
target-language prefix are excluded.

The family-private native tokenizer preserves the published NFKC normalization,
whitespace rules, Metaspace BPE, vocabulary offset, language-tag whitespace
consumption and special-token decoding. Each request runs the encoder once and
recomputes decoder prefixes. The profile covers text translation; speech
recognition, speech synthesis, voice conversion, sampling, chat templates,
quantization, batching and parallel sharding are unsupported. KV cache overrides
are rejected. The original legacy checkpoint is read with
`torch.load(weights_only=True)`.

```bash
python -m tensorrt_model_connect build /path/to/hf-seamless-m4t-medium \
  -o seamless.bundle --family seamless_m4t --task text_generation \
  --precision fp32 --max-sequence-length 256
trtmc run seamless.bundle --prompt 'The sky is blue.' --max-new-tokens 16 \
  --runtime-root /path/to/runtime
```

`--source-language-token-id` and `--forced-bos-token-id` expose native language
selection in the CLI. Source IDs come from the tokenizer's language tags; target
IDs come from `generation_config.json`'s `text_decoder_lang_to_code_id` map.

Tests compare padded and unpadded encoder/decoder stages to the original
modules, verify tokenizer parity across Unicode and special-token cases, and
require exact full-checkpoint generated tokens and text for English-to-French,
English-to-German and Spanish-to-English translations. Native repeated-request,
invalid-request and recovery checks, plus default and explicit-language CLI
calls, exercise the public request lifecycle.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/seamless_m4t/tests --e2e-model seamless_m4t -q
```
