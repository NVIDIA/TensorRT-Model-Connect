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
engine and `--precision fp16 --quantization fp8` an FP8 engine (see FP8
quantization). In fp16 the weights, the retrieval adapters, the rotation, the
attention and the layer norms run in fp16; mean pooling and the L2
normalization run in float32 and the embedding output stays float32. A
256-token request, TensorRT 11.4: B200 7.88 -> 2.47 ms, B300 7.52 -> 2.24 ms;
the plan is 1,083 MiB instead of 2,162 MiB. On SciFact (5,183 documents with
the passage adapter, 300 queries with the query adapter) nDCG@10 is 0.7062
(fp16) against 0.7062 (fp32 engine), document cosine to the fp32 engine mean
0.999995, minimum 0.99987; no output is non-finite on random, repeated and
2-token inputs. The fp16 E2E case bounds the cosine at 0.9999 and the value
error at 0.005 (measured at least 0.999992 and at most 5.2e-4).

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint while
the engine is built; no FP8 weights are stored. No FP8 checkpoint of this
model exists, so the recipe follows the embedding-model guideline (ModelOpt
and Edge-LLM public recipes): the encoder linears W8A8.

| Part | Precision |
|---|---|
| base weights of the fused query/key/value `mixer.Wqkv` (one GEMM), `mlp.fc1` and `mlp.fc2` of the 24 layers | FP8 e4m3: weight scale per output channel (`amax / 448`, floor 2^-24), static per-tensor input scale |
| attention output `mixer.out_proj` | fp16: an FP8 Quantize right after the attention does not build on TensorRT 11.4 |
| retrieval adapters (rank 4, on the unquantized input), embeddings, layer norms, rotation, attention, GELU, pooling | fp16 (pooling in float32) |

The input scales are `max(abs(input)) / 448` over 256 cnn_dailymail articles
(passage adapter), their highlights (query adapter) and 64 articles without an
adapter (`calibrate_fp8_scales.py`), stored in `fp8_activation_scales.json`
keyed by the model config. A scale above 20 times the median of its kind
would stay fp16 (none did).

A 256-token request, TensorRT 11.4: B200 2.39 -> 2.35 ms (1.02x), B300 2.24
-> 2.28 ms (0.98x); the plan is 820 MiB instead of 1,083 MiB. SciFact
nDCG@10 is 0.7034 against 0.7062 for the fp16 and float32 engines; the
document embeddings keep cosine 0.9962 (mean) and 0.983 (minimum) with the
float32 engine and the top-1 document of 96% of the queries; no output is
non-finite on random, repeated and 2-token inputs.
The FP8 E2E case bounds the cosine at 0.99 and the value error at 0.03
(measured at least 0.9964 and at most 0.011); activation scales scaled by 0.1
or 0.3 give cosine 0.21 to 0.28 and fail it.
