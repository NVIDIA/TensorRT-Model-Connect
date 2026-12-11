# T5

This family builds the original T5 encoder-decoder models for the
`text_generation` task as an encoder engine and a decoder engine
(`google-t5/t5-small` and `google-t5/t5-base` in the manifests; `t5-large` and
`t5-3b` load through the same code path). Batch is 1. The decoder recomputes
the cross-attention K/V projections of the encoder output at every step. The
manifests cover fp16 for t5-small and t5-base, and fp32 with tensor
parallelism (4 GPUs) for t5-small. Feed-forward output projections and
residual streams stay in fp32 so they do not overflow before normalization.

## Quantization

`--quantization fp8` quantizes the original checkpoint at build time (#1998).
The evaluation in #1998 used `--precision fp16` for t5-small and
`--precision fp32` for every size. Encoder
and decoder q, k, v, cross-attention q, k, v and both feed-forward projections
of every layer get per-tensor FP8 weights (amax / 448) and static activation
scales from `fp8_activation_scales.json` (ModelOpt `FP8_DEFAULT_CFG`,
CNN/DailyMail and WMT16 prompts). Dequantize and the matmul run in the build
precision, except that the feed-forward output projection runs in fp32. The
attention output projections, shared embedding, relative
position bias, RMSNorms and `lm_head` stay unquantized. Scales ship for
t5-small, t5-base, t5-large and t5-3b. In the evaluation for #1998, BLEU and
ROUGE stayed within 0.8 point of the unquantized engine of the same precision.

### NVFP4

NVFP4 was not tried; no NVFP4 engine was built. The large FP8 speedups in #1998
(t5-3b decoder step 2.59x on B200 and 2.30x on B300) are against fp32 CUDA-core
GEMMs, which were the previously required unquantized precision for t5-base and
larger. The FP8 engine is not bound by weight reads (numbers from #1998, t5-3b,
B200, TensorRT 11.4, batch 1):

| Item | t5-3b |
|---|---|
| FP8 decoder plan | 2.37 GB |
| Time to read it at about 8 TB/s | 0.30 ms |
| FP8 decoder step | 2.66 ms |
| Weight reads as share of the step | 11% |
| FP8 GEMM and GEMV time, decoder step / encoder call | about 1.1 ms of 2.66 ms / 0.87 ms of 4.2 ms |

Halving the quantized GEMM time would save at most about 0.55 ms per decoder
step (20%) and 0.45 ms per encoder call (10%). The rest of the time is the fp32
attention output projections, attention and small kernels. Revisit together
with a TensorRT release that can quantize the attention output projections.

## Native Unigram tokenization

The native Unigram tokenizer keeps vocabulary and Viterbi path scores in
`double`. With `google-t5/t5-small` tokenizer revision
`df1b051c49625cf57a3d0d8d3863ed4d13564fe4`, float accumulation encoded `lll`
as `[3, 195, 40]` instead of the HF Tokenizers result `[3, 40, 195]`.
`t5_unigram_scores` covers the reduced official vocabulary, close scores,
exact ties and a single unknown character through the public tokenizer factory.
The strict winner comparison remains unchanged.

Consecutive selected Unigram paths with the unknown ID are fused within each
pre-tokenized span. The combined input substring is looked up in the model
vocabulary again, otherwise it emits UNK. This includes vocabulary matches with
the unknown ID, such as normalized fullwidth `<unk>` spellings. Separately
extracted added tokens retain their own IDs. `t5_unigram_unknown` covers ASCII,
multibyte, vocabulary relookup and ordinary-token boundaries; the normalizer
fixture also covers fullwidth input that maps to an unknown-ID vocabulary piece.

Precompiled normalization reads the checkpoint's serialized charsmap instead
of approximating it with control-character and whitespace rules. Precompiled
and ASCII Lowercase stages execute in Sequence order. Malformed base64, trie,
replacement offsets and UTF-8 pools fail at load. The family owns its Unicode
16 grapheme data under Unicode-3.0; see `runtime/UNICODE-LICENSE.txt`.
`t5_precompiled_normalizer` covers mapping-dependent results, composition,
deletion, stage order, corrupt maps, valid suffix pools and missing/null controls.
The Flan-T5 `Replace` stage with regex ` {2,}` and replacement ` ` collapses
consecutive ASCII spaces in Sequence order; other Replace settings fail at load.

Added tokens are extracted before or after normalization according to their
`normalized` flag. Matching uses the leftmost occurrence and longest content,
preserves repeated special-token IDs, and applies Unicode `lstrip`/`rstrip`.
`WhitespaceSplit` uses Unicode White_Space, including NEXT LINE (U+0085).
Standalone Metaspace preserves repeated and trailing ASCII spaces and existing
`▁` markers. Encoding honors `split` and the `always`/`never` prefix schemes;
an optional preceding `WhitespaceSplit` removes Unicode whitespace first.
The legacy `add_prefix_space=false` form also disables prefixing when no scheme
is present, although Tokenizers 0.23.3 rejects that legacy-only spelling.
Missing or null pre-tokenizers encode the normalized span directly. Other
pre-tokenizer stages/orders, custom markers and the `first` prefix scheme fail
at load. `t5_unigram_pretokenizer` covers these configurations and added-token
boundaries. With `split=false`, Viterbi spans can grow to the entire transformed
segment, potentially increasing peak working memory; concurrency impact is unmeasured.
`t5_added_tokens` covers these paths, special framing and rejection of
unsupported `single_word` or empty normalized patterns. Raw and normalized
patterns are stored separately; normalization of patterns happens at load.

Decode filters added tokens marked special, including official sentinels and UNK,
before applying Metaspace to each retained token. Replacement markers in the first
retained token are removed; markers in later tokens become spaces, even when the
first token decoded to an empty string. `t5_unigram_decode` covers these boundaries,
non-special added tokens and skipped IDs under plain and framed factories.

These scoped regressions do not establish every tokenizer or decoder profile,
GPU generation quality or performance. Host score storage grows from 32 to 64
bits; charsmap/trie storage is now loaded, fused UNK spans perform another trie
lookup, and memory/latency are unmeasured.
