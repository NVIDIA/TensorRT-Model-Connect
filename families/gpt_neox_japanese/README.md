# GPT-NeoX Japanese token features

This family implements `abeja/gpt-neox-japanese-2.7b` at revision
`c4958c0a96d523dd8841fc38da0741056ce470ec` as `text_to_token_features`
in FP32 on one GPU. Supply pretokenized checkpoint IDs; the output contains
every final 2560-dimensional token row. All supplied positions are valid.

The graph includes all 32 layers, the checkpoint's per-head interleaved QKV
weights, full rotary positions with 80-dimensional heads, sequential
attention/MLP residuals, exact GELU, both layer norms per block, the final
layer norm, and the last attention layer's separate dense bias.
The default profile is 1–64 tokens, configurable up to 2048.

The manifest qualifies lengths 1, 5, 13, 32, and 64, ID 0, repeated requests,
and invalid inputs. One native SDK task handles all valid requests, and its
outputs are compared against the independent Transformers FP32 backbone at
`atol=0.001`, `rtol=0.0001`. Raw Japanese tokenization, vocabulary scores,
KV caching, and generation are outside this Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/gpt_neox_japanese/tests --e2e-model gpt_neox_japanese -q
```

Set `TRTMC_GPT_NEOX_JAPANESE_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_gpt_neox_japanese.so`. Set
`TRTMC_NATIVE_BUILD_DIR` to a CMake build with tests enabled. Without a model directory,
the pinned snapshot must be locally cached.
