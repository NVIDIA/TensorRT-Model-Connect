# MarkupLM default-XPath token features

This family implements `microsoft/markuplm-base` at revision
`7b1ef356189e6803bd5b58b305c783fd1d395ae6` as `text_to_token_features`
in FP32 on one GPU. It consumes pretokenized IDs and returns every final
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
