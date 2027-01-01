# SeamlessM4T text translation

This family owns the text-to-text path of
`facebook/hf-seamless-m4t-medium` at revision
`ecf60d4df63baaac3f82ae6a7ad7adcb19dcb26c`. The `text_generation` Task runs
FP16 (default) or FP32 TensorRT engines for the 12-layer text encoder and
12-layer translation decoder, with the published tied vocabulary projection, scaled embeddings,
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
  --max-sequence-length 256
trtmc run seamless.bundle --prompt 'The sky is blue.' --max-new-tokens 16 \
  --runtime-root /path/to/runtime
```

## Precision

`--precision fp16` (the default) builds FP16 engines: weights, activations,
attention and the tied head run in FP16, layer-norm statistics in FP32, and the
engine inputs and outputs stay FP32, so the native runtime is the same for both
precisions. The FP16 graphs clamp the runtime's `-1e30` padding mask and the
causal mask to `-3e4`, a finite FP16 value. `--precision fp32` builds the FP32
engines of earlier releases (the same network as before).

Measured with TensorRT 11.5, batch 1, a 24-token source and 64 decoder steps
(the decoder recomputes all 256 rows per step); KL is the mean KL(Hugging Face
FP32 || engine), teacher-forced on the FP32 greedy translations of 40 held-out
sentences in 15 language pairs (674 steps); "exact" counts greedy translations
equal to the FP32 model's. FP16 rows give the range of two builds:

| Build | GPU | Encoder | Decoder step | Request | Plans | KL | Top-1 | Exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | B200 | 2.79 ms | 4.22 ms | 272.8 ms | 3351 MiB | 2e-8 | 100% | 40/40 |
| FP16 | B200 | 0.42-0.44 ms | 0.80-0.81 ms | 51.3-52.3 ms (5.2-5.3x) | 1678 MiB | 4e-6 to 5e-6 | 99.6-99.9% | 37-39/40 |
| FP32 | B300 | 2.68 ms | 4.06 ms | 262.7 ms | 3351 MiB | 2e-8 | 100% | 40/40 |
| FP16 | B300 | 0.42 ms | 0.77-0.78 ms | 49.9-50.4 ms (5.2-5.3x) | 2179 MiB | 3e-6 to 2e-5 | 99.9% | 39/40 |

The FP16 translations that differ are equally valid wordings after a near tie.
The largest activation of the FP32 model on these sentences and on 14 stress
inputs (a 242-token paragraph, repeated characters, digits, punctuation, URLs,
emoji, mixed scripts) is 19389 (encoder residual stream), below the FP16 limit
65504; no FP16 output was non-finite, and the stress translations match the FP32
model's in 13 to 14 of 14.

## Languages

`--source-language-token-id` and `--forced-bos-token-id` expose native language
selection in the CLI. Source IDs come from the tokenizer's language tags; target
IDs come from `generation_config.json`'s `text_decoder_lang_to_code_id` map.

## Tests

Tests compare padded and unpadded FP32 and FP16 encoder/decoder stages to the
original modules, verify tokenizer parity across Unicode and special-token cases, and
require exact full-checkpoint generated tokens and text of the FP32 and FP16
bundles for English-to-French, English-to-German and Spanish-to-English
translations. Native repeated-request,
invalid-request and recovery checks, plus default and explicit-language CLI
calls, exercise the public request lifecycle.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/seamless_m4t/tests --e2e-model seamless_m4t -q
```
