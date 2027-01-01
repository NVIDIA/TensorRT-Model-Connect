# MarkupLM default-XPath token features

This family implements `microsoft/markuplm-base` at revision
`7b1ef356189e6803bd5b58b305c783fd1d395ae6` as `text_to_token_features`
on one GPU, in fp16 by default (`--precision fp32` for float32). It consumes pretokenized IDs and returns every final
768-dimensional encoder row.

The Task uses the reference's defaults for omitted auxiliary inputs:
token type 0 and a fully padded XPath, with tag ID 216 and subscript ID 1001
at each of the 50 depths. The graph evaluates the learned XPath embedding
projection, word/position/type embeddings, exact GELU, and all 12 encoder layers.
ID 1 receives position 1 and does not advance the non-padding position counter;
other positions start at 2. All supplied tokens still participate in attention.

The default sequence profile is 1–64 tokens, configurable up to 512. The
manifest qualifies lengths 1, 5, 13, 32, and 64, embedded ID 1, repeated
requests, and invalid inputs against the independent FP32 Transformers model
with XPath arguments omitted at `atol=0.001`, `rtol=0.0001`.
HTML parsing, caller-supplied XPath/segment inputs, the pretraining heads,
and raw text tokenization are outside this Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/markuplm/tests --e2e-model markuplm -q
```

Set `TRTMC_MARKUPLM_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_markuplm.so`. Without a model directory,
the test requires the pinned checkpoint in the local Hugging Face cache.

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the float32
engine (TF32 off). In fp16 every weight, the embeddings with the default XPath
projection, the projections, attention and GELU run in fp16, the layer-norm
statistics stay float32 and the features are returned as float32, so the
runtime is unchanged. Engine time (TensorRT 11.5, default 64-token profile,
median of back-to-back enqueues):

| GPU | fp32, 16 / 64 tokens | fp16 (default), 16 / 64 tokens |
|---|---|---|
| B200 | 1.34 / 1.43 ms | 0.35 / 0.35 ms |
| B300 | 1.32 / 1.40 ms | 0.34 / 0.35 ms |

The plan is 253 MiB instead of 503 MiB. On 128 held-out WikiText-2 test
paragraphs (96 of 64 tokens and 32 shorter, 7,367 token rows; tokenized with
the RoBERTa vocabulary and merges, each ending with the end token) the fp16
features differ from the float32 Transformers model by at most 0.0035
relative L2 per token row (median 0.0017, lowest cosine 0.99999, largest
element error 0.05). The same 32 shorter sequences cut without the end token
have two token rows at 0.08 to 0.12, as PyTorch in fp16 (0.11). The fp16 E2E
case bounds the largest element error at 1.0 and the relative L2 error of
every token row at 0.1 (measured at most 0.34 and 0.023 on B200 and B300);
the fp32 case keeps `atol=0.001`, `rtol=0.0001`.
