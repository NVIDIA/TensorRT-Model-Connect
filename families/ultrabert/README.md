# Vela Ultrabert backbone token features

This family implements the complete Ultrabert backbone of `vllm-sr/vela3-fast`
at revision `fa60e3aa41132c60bf05a84cabfdced39cb6d4f7` as
`text_to_token_features` in FP32 on one GPU. Supply pretokenized checkpoint
IDs; the result contains all final 1024-dimensional token rows.
All supplied IDs participate in bidirectional attention, including ID 0.

The graph implements all 24 layers, the configured per-layer rotary bases,
global and local attention, RMSNorm, SwiGLU, and final RMSNorm. Local windows
include positions up to 128 tokens on either side. Position IDs start at zero.
The default build profile is 1–192 tokens, bounded by the checkpoint's declared
32768-token context when changed explicitly.

The checkpoint stores the backbone under `encoder.*` alongside decision heads.
The builder uses only that prefix. The independent reference instantiates the
reviewable copy of the pinned upstream `UltrabertModel` in `tests/reference/`
and loads those same backbone tensors with `strict=True`. The eager reference
reads the checkpoint configuration and SafeTensors weights as data. Both
the builder and the validation path avoid executing Python from the model
cache. See [NOTICE](NOTICE) for the encoder source, license, and local changes.

The E2E manifest qualifies CLI lengths 1, 5, 128, 129, and 192, ID 0, and
invalid inputs. A C++ SDK consumer compares 5-, 192-, and 5-token requests
on one loaded model against the independent FP32 eager reference at
`atol=0.001`, `rtol=0.0001`. Vela's decision heads, adapters, document schema,
and raw text tokenization are outside this backbone Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/ultrabert/tests --e2e-model ultrabert -q
```

Install `families/ultrabert/requirements.txt` in the family environment. Set
`TRTMC_ULTRABERT_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and
`TRTMC_RUNTIME_ROOT` to the directory containing the native backend and
`libtrtmc_model_ultrabert.so`. Enable `TRTMC_BUILD_TESTS` and set
`TRTMC_NATIVE_BUILD_DIR` to the CMake build root containing
`test_ultrabert_sdk_cpp`. Without a model directory, the pinned snapshot
must be locally cached.
