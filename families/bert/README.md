# BERT runtime tasks

The family implements `encoding` (first-token hidden features) and `embedding`
(mean-pooled, L2-normalized hidden features). Its CLI exposes `encode` and `embed`.

Reranking builds, legacy reranking bundles and the old `rerank` CLI command are
rejected. The encoder graph has no trained scoring head; the first hidden-state
coordinate is not a relevance score. Real reranking support requires the
checkpoint scoring head and matching query/document pair tokenization.

Encoding and embedding bundles keep their existing tasks and results. The CPU
capability and CLI tests use deterministic tensors; they do not establish
pretrained TensorRT/GPU parity or performance.

This family builds BERT encoders as one TensorRT engine for the `encoding` and
`embedding` tasks: `google-bert/bert-base-uncased` and the embedders
`sentence-transformers/all-MiniLM-L6-v2`,
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`,
`BAAI/bge-small-en-v1.5` and `intfloat/multilingual-e5-small` in the manifests.
Batch is 1. The manifests build fp16, bf16 (`bge-small-en-v1.5`) and fp32 with
tensor parallelism (`bert-base-uncased`, 4 GPUs).

## Unigram score precision

Metaspace respects `split` in both top-level and supported Sequence configurations.
Missing or true values keep replacement-delimited boundaries; false keeps each
transformed span together for Viterbi. A preceding WhitespaceSplit still separates
its spans before Metaspace runs.

Vocabulary scores, unknown-token penalties and accumulated path scores use
double precision, matching the reference tokenizer. Float rounding can select
different token IDs when competing paths have close scores. Exact ties retain
the existing strict winner comparison.

Rebuild the family runtime after this change. Host score elements grow from
32 to 64 bits; process memory and latency have not been measured. Tokenizer
validation does not qualify checkpoint embeddings, model quality or performance.

## Quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint at build
time (#2075). Query, key, value, `intermediate.dense` and `output.dense` of every
layer get per-tensor FP8 weights (amax / 448) and static activation scales from
`fp8_activation_scales.json` (ModelOpt `FP8_DEFAULT_CFG`, WikiText). The
attention output projection, embeddings, layer norms, attention and GELU stay
16-bit. Scales ship for `bert-base-uncased` and `bert-large-uncased`. TensorRT
11.4, batch 1, seq 512: FP8 is 1.04x to 1.07x faster than fp16, the plan is 35%
(base) and 41% (large) smaller, and SST-2 accuracy stays within 0.12 point of
PyTorch.

### NVFP4

NVFP4 was not tried; no NVFP4 engine was built. BERT at batch 1 is not bound by
weight reads (numbers from #2075, B200 and B300, TensorRT 11.4):

| Item | base | large |
|---|---|---|
| FP8 projection weights | 78 MB | 277 MB |
| Time to read them at about 8 TB/s | about 0.01 ms | about 0.035 ms |
| fp16 engine call, batch 1, seq 128 to 512 | 0.36 to 0.56 ms | 0.77 to 1.22 ms |
| Weight reads as share of the call | 2% to 3% | 2% to 3% |
| FP8 vs fp16, batch 1, seq 512 | 1.04x to 1.07x | 1.04x to 1.06x |

4-bit weights could save at most the weight-read time. The GEMMs at 128 to 512
rows are compute bound, and NVFP4 adds one dynamic quantize kernel per
projection.

## Design study for single-label sequence classification

For [#3893](https://github.com/NVIDIA/TensorRT-Model-Connect/issues/3893),
**build the classifier only when the caller requests `text_to_head_scores`**.
Keep `encoding` as the default. This is a proposal. The current
[task declaration](support.py) covers encoding and embedding only.

### What the checkpoint computes

[ProsusAI/finbert at 0bc2ac1](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031)
declares `BertForSequenceClassification`. Its [config](https://huggingface.co/ProsusAI/finbert/blob/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031/config.json)
maps columns 0, 1 and 2 to **positive, negative, neutral**, respectively.
Both label maps agree. All four tensors below are present in
`model.safetensors` as FP32.

| Operation | Weight and shape | Bias and shape |
| --- | --- | --- |
| Pooler | `bert.pooler.dense.weight` [768, 768] | `bert.pooler.dense.bias` [768] |
| Classifier | `classifier.weight` [3, 768] | `classifier.bias` [3] |

With the checkpoint's uncased WordPiece tokenizer, "Profits rose sharply."
gives IDs `[101, 11372, 3123, 9249, 1012, 102]` including CLS and SEP.
The attention mask is all ones and segment IDs are zero. For one input,
take the final CLS row. Dropout is inactive in evaluation mode.
Using the checkpoint's weight layout, the [reference](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/bert/modeling_bert.py)
computes

```text
cls    = last_hidden_state[:, 0, :]             # [1, 768]
pooled = tanh(cls @ pooler_weight.T + pooler_bias)
logits = pooled @ classifier_weight.T + classifier_bias  # [1, 3]
```

The CPU reference used PyTorch 2.14.0 and Transformers
5.2.0. Each row is a separate call. Applying the equations to
`model.bert(**inputs).last_hidden_state` with the stored tensors passed
`torch.testing.assert_close` against `model(**inputs).logits` before rounding.
Loading reported no missing or mismatched keys and one unexpected buffer,
`bert.embeddings.position_ids`. This establishes a reference only.

| Input | positive | negative | neutral |
| --- | ---: | ---: | ---: |
| Profits rose sharply. | 1.439316 | -0.433762 | -1.985973 |
| Profits fell sharply. | -1.573366 | 2.943891 | -1.072301 |

### Smallest family change

The [loader](weights/__init__.py) already reads an optional pooler and
transposes its weight. Require it for scoring and load the top-level
classifier separately. In the [graph](model.py), branch from the final
hidden state and expose only logits for this build. Bind the score Task
in the [runtime](runtime/pipeline.h) only for a validated scoring bundle.
Keep the existing feature paths unchanged.

Including the head whenever weights exist would let one bundle serve both
features and scores. It would also add another engine output and require
the [pipeline](runtime/pipeline.cpp) to select outputs by name because it
currently infers hidden width from the first output. Prefer separate builds
until applications need both Tasks from one loaded model. Separate builds
duplicate encoder storage for those applications.

### What callers can recover

The [head-score view](../../core/api/include/trtmc/features.h) can return
three floats with rank 2, shape `[1, 3]`, kind `TRTMC_SCORE_LOGIT`,
CLS dense/tanh pooling and no normalization. It has no field for class
names. Store the ordered names with the scoring bundle and require callers
to read that mapping alongside the scores. A caller with only the result
cannot recover the names. If self-contained named scores are required,
consult SDK maintainers about a versioned result using the existing
[label-score view](../../core/api/include/trtmc/scores.h) before shipping.

### Checks for a future implementation

- Remove each of the four tensors in turn and test wrong dimensions.
  Reject scoring with the offending key before building. An encoder-only
  bundle must reject a score request and retain its original feature behavior.
- Require one unique name per classifier row in numeric ID order and verify
  the inverse map when supplied. Fail a named-score build on unknown order.
  Swap two names in both maps together and check against the pinned ordered
  names independently. Inverse consistency alone misses this error.
- Compare every unrounded logit by index against the reference on both
  inputs. Swap classifier rows and corresponding biases while leaving names
  fixed and verify that parity fails even though the shape still matches.
