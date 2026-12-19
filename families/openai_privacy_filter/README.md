# openai_privacy_filter

Token classifiers of the Transformers `openai_privacy_filter` architecture
(`OpenAIPrivacyFilterForTokenClassification`), the PII detectors derived from
`openai/privacy-filter`, for example
[`OpenMed/privacy-filter-nemotron-v2`](https://huggingface.co/OpenMed/privacy-filter-nemotron-v2)
(221 BIOES labels over 55 PII categories).

## Task

`text_to_head_scores`: one request is one text (or one list of token ids). The
family tokenizes it without framing tokens, runs it through the engine once and
returns the raw label logits of every token as a `[tokens, labels]` matrix
(`score_kind` `logit`, `pooling` and `normalization` `none`). Column `j` is the
checkpoint's `id2label[j]`; the bundle's `runtime.json` lists the label names in
that order. Span decoding (BIOES, Viterbi, merging) is left to the caller; the
Task carries no token offsets.

```bash
trtmc build OpenMed/privacy-filter-nemotron-v2 --output privacy-filter.bundle
trtmc encode privacy-filter.bundle --text "Call Sarah at 415-555-0123."
```

## Graph

- token embedding gather, then per layer: RMSNorm, Q/K/V with bias, rotary
  embedding on interleaved pairs from YaRN tables, Q and K each scaled by
  `head_dim ** -0.25`, grouped-query attention over the bidirectional band
  `|i - j| <= sliding_window` with one sink logit per head appended to the
  softmax, output projection;
- RMSNorm, router with bias, top-k over the raw router logits, softmax over the
  selected logits, clamped SwiGLU experts (`(up + 1) * gate * sigmoid(alpha *
  gate)`), weighted sum of the selected expert outputs;
- final RMSNorm and the `score` head.

Attention runs in blocks of `sliding_window` queries against their three
neighbouring key blocks, so its cost grows linearly with the sequence. Every
expert is evaluated for every token (one GEMM over all experts, then a gather of
the selected outputs), which costs `num_local_experts / num_experts_per_tok`
times the routed work. `max_sequence_length` defaults to 4096 (at most
`max_position_embeddings`); longer inputs are refused rather than truncated or
windowed.

## Precision

`--precision` sets the type of the projection, expert and attention GEMMs:
`fp16` (default), `bf16` or `fp32` (TF32 disabled). The residual stream,
RMSNorm, rotary embedding, router and top-k, attention softmax and `score` head
are float32 in every precision, and the logits are float32. FP16 keeps more
mantissa than BF16 and is closer to the float32 reference at the same speed.

Measured on the `nvidia/Nemotron-PII` test split (300 texts, 61k tokens, plus
eight 4096-token documents) against the Transformers float32 model, and full
request time (input copy, engine, logits copy) with TensorRT 11.4:

| Precision | Label agreement | KL mean | B200 128 / 4096 tokens | B300 128 / 4096 tokens |
| --- | ---: | ---: | ---: | ---: |
| fp32 | 100% | 1e-9 | 8.4 / 194 ms | 8.1 / 188 ms |
| fp16 (default) | 99.99% | 1.1e-5 | 1.7 / 16.2 ms | 1.6 / 15.3 ms |
| bf16 | 99.98% | 2.7e-5 | 1.7 / 15.9 ms | 1.6 / 14.9 ms |

Transformers itself in bfloat16 agrees on 99.97% of the labels (KL 4.1e-5).

## Quantization

`--quantization fp8` (with `--precision fp16` or `bf16`) quantizes the
all-experts gate/up GEMM of every layer to FP8 (W8A8) while the engine is built;
the default stays `--quantization none`. No FP8 checkpoint of the model is
published, so the original checkpoint is quantized: each weight column gets the
scale `amax / 448`, and each layer's expert input a static scale from
`fp8_activation_scales.json`. Those scales were calibrated once with
`calibrate_scales.py` (`max(abs(input)) / 448`, the ModelOpt max statistic) on
1000 texts of the `nvidia/Nemotron-PII` train split, joined into 4096-token
documents, with Transformers in float32. A checkpoint with another model config
or other weights has no scales and is refused. The expert down projection, the
attention projections, the router, the embedding and the `score` head keep the
build precision.

Measured with TensorRT 11.5 on the same test data as above (full request time):

| Build | Label agreement | KL mean | Engine | B200 16 / 128 / 4096 tokens | B300 16 / 128 / 4096 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp16 (default) | 99.993% | 1.2e-5 | 2.61 GiB | 1.76 / 1.76 / 19.0 ms | 1.74 / 1.73 / 16.3 ms |
| fp16 + fp8 | 99.989% | 2.5e-5 | 1.84 GiB | 1.38 / 1.45 / 17.0 ms | 1.36 / 1.45 / 14.4 ms |
| bf16 + fp8 | 99.977% | 4.2e-5 | 1.84 GiB | 1.31 / 1.42 / 16.9 ms | 1.34 / 1.49 / 14.3 ms |

FP8 is 1.20x to 1.28x faster up to 128 tokens and 1.12x to 1.14x at 4096 tokens
(1.01x to 1.15x in between); its labels stay closer to the float32 reference
than Transformers in bfloat16. In a screen, also quantizing the expert down
projection made the engine slower (B200 4096 tokens 16.3 instead of 14.9 ms),
and FP8 attention projections gave no speedup at 3x to 10x the KL, so they stay
16-bit.

## Tokenizer

The runtime implements the checkpoint's `tokenizer.json` natively: added tokens
first (leftmost-longest), then the o200k split rule, byte-level symbols and BPE
with whole-piece lookup (`ignore_merges`). It refuses any other tokenizer
configuration. The split rule's character classes come from the Unicode 16.0
[UnicodeData.txt](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt)
and [PropList.txt](https://www.unicode.org/Public/16.0.0/ucd/PropList.txt)
(White_Space), redistributed under Unicode License v3 in `UNICODE_LICENSE.txt`,
which is installed with this family. Regenerate the table with:

```bash
python families/openai_privacy_filter/tools/generate_unicode_classes.py \
  UnicodeData.txt PropList.txt families/openai_privacy_filter/runtime/unicode_classes.h
```

## Tests

- `tests/test_support.py`, `tests/test_unicode_classes.py`: CPU, no checkpoint.
- `tests/cpp/test_openai_privacy_filter_tokenizer.cpp`,
  `tests/cpp/test_openai_privacy_filter_task_contract.cpp`: CPU (`ctest`).
- `tests/test_quantization.py`: FP8 weight and scale rules, the scale file, the
  refused requests (CPU), and a tiny FP8 engine against fp16 (GPU).
- `tests/test_e2e.py`: builds each manifest's bundle (fp32, fp16 and FP8) and
  compares the native tokenizer, CLI, `--token-ids` path and C/C++ SDK
  consumers with the Transformers float32 reference on the GPU. It needs
  `requirements.txt`.

Repository source retains its Apache-2.0 notices. Checkpoints are distributed by
their publishers under their own licenses and are not included.
