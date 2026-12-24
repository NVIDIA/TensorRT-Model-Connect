# BigBird-Pegasus short-input encoder features

Install this family's build dependencies with
`python -m pip install -r families/bigbird_pegasus/requirements.txt`.

This family implements `google/bigbird-pegasus-large-arxiv` at revision
`c5ae494f3d319933617d513f8491c5be87f5d35b` as `text_to_token_features`
on one GPU, in fp16 by default. Supply pretokenized IDs; every supplied position is valid,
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

## Precision

The build accepts `fp16` (default), `bf16`, and `fp32`. In the 16-bit builds,
the projections, attention, and GELU run in the selected type. The residual
stream, the layer norms, and the output stay in FP32: the residual reaches about
8e4 in this checkpoint, which overflows fp16.

Measured with TensorRT 11.5, one request:

| Build | 64 tokens B200 | 64 tokens B300 | 704 tokens B200 | 704 tokens B300 | Plan size |
|---|---|---|---|---|---|
| fp32 | 2.31 ms | 2.28 ms | 12.4 ms | 12.6 ms | 1,162 MiB |
| fp16 | 0.50 ms | 0.44 ms | 1.7 ms | 1.2 ms | 582 MiB |

On 16 arXiv test documents truncated to 704 tokens, fp16 encoder features have
0.2-0.5% relative error against the FP32 build. Feeding them to the FP32
Transformers decoder gives next-token KL at most 1.3e-5, 99.8% top-1
agreement, and the same ROUGE-L against the reference abstracts (0.253 versus 0.251). `bf16`
has about 2% relative error. The `bigbird-pegasus-arxiv-short-encoder-fp16`
E2E case checks fp16 features against the FP32 Transformers encoder with a
minimum per-token cosine of 0.97 and a maximum relative error of 0.05.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/bigbird_pegasus/tests --e2e-model bigbird_pegasus -q
```

Set `TRTMC_BIGBIRD_PEGASUS_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_bigbird_pegasus.so`. Without an explicit model
directory, the pinned checkpoint must be locally cached.
