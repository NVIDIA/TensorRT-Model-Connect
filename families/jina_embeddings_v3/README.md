# jina_embeddings_v3

The native builder uses the project's shared Transformers version. Upstream
parity runs in a separate interpreter so reference dependencies cannot replace
the native build environment's packages.

The family manifest declares `reference_environment: isolated`. With the native
wheel available in `dist/`, prepare the runtime and reference environment before
offline validation:

```bash
MODEL=jina_embeddings_v3 python3 -m tools.ci pipeline setup
```

Setup installs `tests/requirements.txt` in `.ci/reference/jina_embeddings_v3`
(under `TRTMC_CI_STATE_DIR` when configured). The E2E selects that environment
through the repository's prepared-interpreter resolver, which checks its setup
receipt against the current requirements. No manual reference-interpreter
override is needed. Reference subprocesses do not inherit `PYTHONPATH` or
`PYTHONHOME` from the builder environment.

Run the family E2E with the pinned checkpoint and built native runtime configured.
The reference entry point requires Transformers 5.20.0; setup requires package
access, while offline validation does not install packages or access the network.
Its token/embedding comparison criteria are unchanged. An explicit local
checkpoint override is reported as unpinned; pinned runs resolve the exact Hub
snapshot in the recipe.

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the float32
engine. In fp16 the weights, the retrieval adapters, the rotation, the
attention and the layer norms run in fp16; mean pooling and the L2
normalization run in float32 and the embedding output stays float32. A
256-token request, TensorRT 11.4: B200 7.88 -> 2.47 ms, B300 7.52 -> 2.24 ms;
the plan is 1,083 MiB instead of 2,162 MiB. On SciFact (5,183 documents with
the passage adapter, 300 queries with the query adapter) nDCG@10 is 0.7062
(fp16) against 0.7062 (fp32 engine), document cosine to the fp32 engine mean
0.999995, minimum 0.99987; no output is non-finite on random, repeated and
2-token inputs. The fp16 E2E case bounds the cosine at 0.9999 and the value
error at 0.005 (measured at least 0.999992 and at most 5.2e-4).
