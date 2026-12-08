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
- `tests/test_e2e.py`: builds each manifest's bundle (fp32 and fp16) and
  compares the native tokenizer, CLI, `--token-ids` path and C/C++ SDK
  consumers with the Transformers float32 reference on the GPU. It needs
  `requirements.txt`.

Repository source retains its Apache-2.0 notices. Checkpoints are distributed by
their publishers under their own licenses and are not included.
