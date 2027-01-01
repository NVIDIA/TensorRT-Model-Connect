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
batching and parallel sharding are unsupported. KV cache overrides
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

## FP8 quantization

`--quantization fp8` quantizes the original checkpoint while the engines are
built (no ModelOpt FP8 or NVFP4 checkpoint of SeamlessM4T exists):

```bash
python -m tensorrt_model_connect build /path/to/hf-seamless-m4t-medium \
  -o seamless-fp8.bundle --family seamless_m4t --task text_generation \
  --quantization fp8 --max-sequence-length 256
```

| Item | Recipe |
| --- | --- |
| FP8 (W8A8, per-tensor) | Every projection of the 12 encoder layers (self-attention q, k, v, out; `ffn.fc1`, `ffn.fc2`) and of the 12 decoder layers (the same plus cross-attention q, k, v, out): 192 GEMMs |
| Build precision | Token embedding, positions, tied head, layer norms and the attention core (FP16 by default, FP32 with `--precision fp32`) |
| Weight scale | `amax(W) / 448`, computed on every build; self-attention q, k, v share one scale, and so do cross-attention k, v |
| Activation scale | Static `amax / 448` of each projection input, calibrated on every build: the FP32 model translates the 43 source sentences of `fp8_calibration.json` (24 language pairs) greedily, up to 64 tokens each. An input above 20 times the median of its kind keeps the build precision; the published checkpoint has none |
| Graph | `activation -> Quantize -> Dequantize(FP16) -> MatMul`, FP8 weight `-> Dequantize(FP16)`; the largest projection output is 4588 (decoder `ffn.fc2`), far below the FP16 limit |

Nothing derived from the weights is stored: FP8 weights and activation scales are
computed on every FP8 build (the FP8 build takes about 110 s, the FP16 build 80 s). An already
quantized checkpoint is refused.

Measured with TensorRT 11.5 as in the precision table above, against the FP16
default built in the same job:

| GPU | FP16 request | FP8 request | Speed | Plans FP16 -> FP8 | KL | Top-1 | Exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B200 | 51.3-52.3 ms | 50.2-50.6 ms | 1.02-1.03x | 1678 -> 1346 MiB (-20%) | 0.0026 | 99.4% | 36/40 |
| B300 | 49.7-50.4 ms | 47.0-47.2 ms | 1.05-1.07x | 2179 -> 1847 MiB (-15%) | 0.0026 | 99.3% | 35/40 |

FP8 with `--precision fp32` keeps the rest of the network in FP32 (B200: 87.7 ms
per request, KL 0.0024). The differing FP8 translations are valid alternative
wordings. On the 14 stress
inputs, FP8 has KL 0.0046 and no non-finite output. A build with all activation
scales x0.3 has KL 0.73 (x0.1: 4.9), which the E2E test catches with its
teacher-forced KL bound. The decoder step reads the 0.5 GB FP16 tied head and
recomputes 256 rows per step, so FP8 projections give a small speed gain.

NVFP4 (W4A4 on the same 192 projections, ModelOpt weight format, activations
quantized at run time with the same calibrated amax) was measured and is not
shipped: it is slower than FP8 (B200 69.1 vs 50.6 ms, B300 63.8 vs 46.5 ms per
request, 0.73x) and its KL is 13 times that of FP8 (0.034, top-1 97.0%, 26/40
translations equal to the FP32 model's).

## Languages

`--source-language-token-id` and `--forced-bos-token-id` expose native language
selection in the CLI. Source IDs come from the tokenizer's language tags; target
IDs come from `generation_config.json`'s `text_decoder_lang_to_code_id` map.

## Tests

Tests compare padded and unpadded FP32 and FP16 encoder/decoder stages to the
original modules, verify tokenizer parity across Unicode and special-token cases, and
require exact full-checkpoint generated tokens and text of the FP32 and FP16
bundles for English-to-French, English-to-German and Spanish-to-English
translations. The FP8 case builds tiny FP8 engines (cosine to the original
module above 0.98) and requires, for the same translations with 64 new tokens,
the reference's first 4 tokens, EOS, an expected word, and a mean
teacher-forced KL(Hugging Face FP32 || bundle) of at most 0.05 per request. Native repeated-request,
invalid-request and recovery checks, plus default and explicit-language CLI
calls, exercise the public request lifecycle.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/seamless_m4t/tests --e2e-model seamless_m4t -q
```
