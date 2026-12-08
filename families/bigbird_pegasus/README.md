# BigBird-Pegasus short-input encoder features

Install this family's build dependencies with
`python -m pip install -r families/bigbird_pegasus/requirements.txt`.

This family implements `google/bigbird-pegasus-large-arxiv` at revision
`c5ae494f3d319933617d513f8491c5be87f5d35b` as `text_to_token_features`
in FP32 on one GPU. Supply pretokenized IDs; every supplied position is valid,
including ID 0. The result contains all final 1024-dimensional encoder rows.

The upstream encoder automatically switches from block-sparse attention to
full bidirectional attention for lengths at most
`(5 + 2 * num_random_blocks) * block_size`, or 704 tokens for this checkpoint.
This family implements that exact short-input path: scaled word embeddings,
learned positions starting at zero, all 16 pre-normalized encoder layers,
bias-free attention projections, GELU-new feed-forward layers, and the final
`layernorm_embedding`. Requests beyond the fallback domain are rejected at build
time. Long block-sparse inputs and the summarization decoder are outside this
Task slice.

The default build profile is 1–64 tokens. The pinned E2E manifest qualifies
lengths 1, 5, 13, 32, and 64, padding IDs as real tokens, repeated requests,
and invalid inputs. It compares native output against the independent FP32
Transformers encoder, letting the reference select its own attention fallback,
at `atol=0.001`, `rtol=0.0001`.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/bigbird_pegasus/tests --e2e-model bigbird_pegasus -q
```

Set `TRTMC_BIGBIRD_PEGASUS_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_bigbird_pegasus.so`. Without an explicit model
directory, the pinned checkpoint must be locally cached.
