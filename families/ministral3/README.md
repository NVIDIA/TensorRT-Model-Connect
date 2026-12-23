# ministral3 — bidirectional Ministral 3 sentence encoders

This family serves `Ministral3Model` checkpoints that are trained as
bidirectional text-embedding encoders and published with a Sentence
Transformers head of mean pooling and L2 normalization, such as
[`nvidia/Nemotron-3-Embed-1B-BF16`](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16).
A causal backbone (`is_causal` absent or true), sliding-window attention, an
unknown RoPE type or another Sentence Transformers head is rejected at build
time.

## Tasks

One bundle holds one encoder engine and serves three Tasks; the build task
selects the primary one (default `text_to_embedding`).

| Task | Result |
| --- | --- |
| `text_to_embedding` (default) | the checkpoint's sentence embedding: the role prompt from `config_sentence_transformers.json` (`query: ` for queries, `passage: ` for documents, none for the default role) is prepended, every token's final hidden state is averaged, the mean is L2-normalized |
| `text_to_pooled_features` | the mean of the final hidden states of the text, without prompt or normalization |
| `text_to_token_features` | the final hidden state of every token with its token ID and UTF-8 byte offsets |

`text_to_pooled_features` and `text_to_token_features` also accept token IDs.
Runtime Config is empty. A request must have at least one token and at most the
bundle's `max_sequence_length`; longer inputs are rejected, never truncated.

## Build options

- Precision `bf16` (default, the checkpoint's stored precision) or `fp32`.
- `max_sequence_length` from 1 to the checkpoint's Sentence Transformers
  `max_seq_length` (32768 for Nemotron-3-Embed); default 8192. Positions at and
  beyond `original_max_position_embeddings` (16384) use the Llama-4 query scale
  `1 + beta * log(1 + floor(position / 16384))` of the reference.
- Quantization `none` (default) or `fp8` with `bf16`; see
  [FP8 quantization](#fp8-quantization).
- One sequence per engine call: `max_batch_size`, tensor or context
  parallelism, other quantization values, KV-cache and image/video options are
  rejected.

## FP8 quantization

`--precision bf16 --quantization fp8` builds an FP8 (W8A8) engine from the
original BF16 checkpoint; FP8 weights are never stored. The default stays
`none`; other quantization values and FP8 with `--precision fp32` are refused,
and so is a checkpoint that is already quantized.

```
trtmc build nvidia/Nemotron-3-Embed-1B-BF16 -o nemotron-3-embed-fp8.bundle \
    --revision c0c9fea93ea424587517f2c59e20db9f1d6bf615 \
    --task text_to_embedding --precision bf16 --quantization fp8
```

| Part | Format |
|---|---|
| Fused q/k/v, fused gate/up and down GEMMs (41 of 48) | FP8 weight (`amax / 448` per output channel, computed at build time) and static per-tensor FP8 input scale (`fp8_activation_scales.json`) |
| Down projection of layer 2 | BF16: its input scale (4.5) is more than 20 times the median of the other layers (massive activation) |
| q/k/v of layers 1, 2, 3, 13 and 15, gate/up of layer 15 | BF16: the 6 GEMMs whose FP8 error moves the embeddings most |
| Attention output projections | BF16: an FP8 Quantize right after the fused attention can fail to build on TensorRT 11.5 |
| Embedding, norms, attention, SiLU, pooling, L2 normalization | as in the bf16 engine |

The input scales were calibrated once with `calibrate_fp8_scales.py`
(ModelOpt `FP8_DEFAULT_CFG`, max calibration) on `cnn_dailymail` 3.0.0 train
text: 256 articles with the document prompt and their highlights with the
query prompt, up to 512 tokens, and 8 sequences of 4096 and 2 of 16384 tokens.
The same tool ranks the FP8 GEMMs on 64 other articles and their highlights by
how much the embeddings move against the float32 model, and keeps the top 6 in
BF16. Only Nemotron 3 Embed 1B
(`ministral3-h2048-l16-i6144-kv8-v131072`) is calibrated; another model config
raises and names the tool.

Engine only, batch 1, TensorRT 11.5, median of 25 runs (ms):

| Profile | B200 bf16 | B200 FP8 | B300 bf16 | B300 FP8 |
|---|---|---|---|---|
| 256 tokens | 1.35 | 1.10 (1.22x) | 1.22 | 1.03 (1.19x) |
| 8192 tokens | 24.8 | 21.8 (1.14x) | 26.4 | 21.8 (1.21x) |

The plan shrinks from 2182 MiB to 1534 MiB. Quality against the float32
Transformers model on 96 WikiText-2 test paragraphs and their first sentences
as queries, and 192 short inputs with the query prompt (the first 6 and the
first 4 words of each paragraph); B200 and B300 give the same values:

| Measure | bf16 | FP8 |
|---|---|---|
| Embedding cosine mean / min | 0.99998 / 0.99989 | 0.99943 / 0.99907 |
| Short-input embedding cosine min | 0.99988 | 0.99822 |
| Top-1 retrieval equal to float32 | 100% | 100% |
| Largest query-document score difference | 0.0023 | 0.0096 |

With every GEMM but the massive activation in FP8 the engine is 2 to 5%
faster at 256 tokens, but the cosine min drops to 0.99852 (short inputs: 0.99649).
Token features lose more than the pooled embedding: on the FP8 E2E case the
token-feature cosine min is 0.966 to 0.976 and the relative L2 error up to
0.26 (bf16: 0.11), so `text_to_token_features` from an FP8 bundle is less exact
than from a bf16 bundle. No output is non-finite.

The FP8 E2E case (`nemotron-3-embed-1b-fp8`) uses the BF16 checks against the
official BF16 run's drift with wider ratios
(`tests/thresholds/nemotron-3-embed-1b-fp8.json`): means at most 40x and maxima
at most 80x. The measured FP8 ratios are at most 26x (means) and 52x (maxima,
the pooled feature). Builds with every activation scale multiplied by 0.1 or
0.3 fail the case.

## Graph

Every token attends to every token. Rounding points follow the Transformers
module at the engine precision: RMSNorm normalizes in FP32, rounds to the
working type, then multiplies by the stored weight; YaRN inverse frequencies are
formed in FP32 in the reference's operation order and the rotary tables are
rounded to the working type; the query scale (Llama-4 factor times
`1/sqrt(head_dim)`) and SiLU are evaluated in FP32 and rounded once. Pooling and
normalization run on the host in FP64 from the FP32 hidden states.

## Tokenizer

`runtime/tokenizer.cpp` implements exactly the `tokenizer.json` contract of the
checkpoint and refuses any other: added tokens are split first
(leftmost-longest); a `Split` with the Tekken regex (`Isolated`) and
`ByteLevel` without regex pre-tokenize; BPE with `ignore_merges` and without
unknown token, byte fallback or dropout; a template that adds no tokens. The
regex is evaluated by a hand-written matcher of its seven alternatives with
Oniguruma's leftmost-first, greedy backtracking order.

Exactness was established against Tokenizers 0.22.2 (within the
`>=0.22.0,<=0.23.0` range that Transformers 5.2.0 accepts). Its `\p{..}` classes
follow Unicode 16.0.0 and its `\s` is the Unicode `White_Space` property: among
Unicode 14.0, 15.0, 15.1, 16.0 and 17.0 tables with either White_Space or ASCII
spaces, only Unicode 16.0 with White_Space reproduced the oracle's splits on all
of about 238,000 probes. `runtime/unicode_data.h` is generated from:

| Data | Source | SHA256 |
| --- | --- | --- |
| General categories L*, M*, N* | [UnicodeData.txt 16.0.0](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt) | `ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f` |
| White_Space | [PropList.txt 16.0.0](https://www.unicode.org/Public/16.0.0/ucd/PropList.txt) | `53d614508e2a0b2305a8aa21cd60d993de9326cdf65993660dfcce4503548583` |

The Unicode notice is in `UNICODE_LICENSE.txt`, installed with native builds
under `share/trtmc/families/ministral3`. Third-party provenance (the Tekken
pattern from Mistral AI's Apache-2.0 tokenizer, the reimplemented Transformers
and Tokenizers algorithms, the checkpoint's OpenMDW-1.1 terms) is in `NOTICE`.

The native tokenizer test checks 634 Split-regex cases recorded from the oracle
on the checkpoint's own pre-tokenizer
(`tests/fixtures/tekken_pre_tokenizer.json`, with the tokenizer revision and
SHA256) and the token IDs of a small synthetic `tokenizer.json` with the same
contract (`tests/fixtures/tekken_tokenizer.json`), and that contract
violations and invalid UTF-8 are refused.

## Validation

`tests/test_e2e.py` builds the bundle and runs the CLI `embed` Task for every
query and document of a case (with their role prompts), the token-feature Task
for every query and document without prompt, the public C and C++ consumers on
the first query and the pooled-feature Task on the first document. The oracle is
the checkpoint's documented Transformers recipe in FP32 with TF32 disabled; the
case texts are written for these tests. Every case requires token IDs identical
to `AutoTokenizer`, byte offsets that tile each input, token features with one
row per token in the reference's shape, L2-normalized embeddings (every norm
within 1e-5 of 1) and the FP32 truth's retrieval ranking: each query's top
document, and the order of any two documents whose truth scores differ by more
than the case's score tolerance (FP32: 1e-5; BF16: 3x the official BF16 run's
largest score difference). Closer documents are ties. A metric that is not a
finite number fails as such.

- FP32 bundles must meet absolute thresholds: embedding cosine at least
  0.999999, query-document score difference at most 1e-5, token-feature cosine at
  least 0.99999 and relative L2 error at most 4.4e-3, pooled-feature cosine at
  least 0.999999 and relative L2 error at most 1.4e-3.
- BF16 bundles are judged only relative to the official BF16 Transformers run's
  drift from the same FP32 truth (1 - cosine, the absolute score difference, or
  the relative L2 error of raw features), on statistics pooled over the case (at
  least 100 tokens of token features): means at most 1.5x and maxima at most 3x
  for embeddings, scores and token features; the pooled feature and every
  repeated long document at most 3x.

The long-context cases reach positions beyond 16384, where the Llama-4 query
scale acts: a bundle built without that scale drifts 5x the official BF16 drift
(BF16) and 70x the FP32 bound on the long document, and both cases reject it.
