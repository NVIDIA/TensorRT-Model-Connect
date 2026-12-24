# GPT-NeoX Japanese token features

This family implements `abeja/gpt-neox-japanese-2.7b` at revision
`c4958c0a96d523dd8841fc38da0741056ce470ec` as `text_to_token_features`
on one GPU, in FP16 by default or FP32 (see Precision). Supply pretokenized checkpoint IDs; the output contains
every final 2560-dimensional token row. All supplied positions are valid.

The graph includes all 32 layers, the checkpoint's per-head interleaved QKV
weights, full rotary positions with 80-dimensional heads, sequential
attention/MLP residuals, exact GELU, both layer norms per block, the final
layer norm, and the last attention layer's separate dense bias.
The default profile is 1–64 tokens, configurable up to 2048.

The manifests qualify lengths 1, 5, 13, 32, and 64, ID 0, repeated requests,
and invalid inputs. One native SDK task handles all valid requests, and its
outputs are compared against the independent Transformers FP32 backbone: the
FP32 build at `atol=0.001`, `rtol=0.0001`, the FP16 build at `atol=1.0` and a
token cosine of at least 0.99. Raw Japanese tokenization, vocabulary scores,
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

## Precision

`precision="fp16"` (the default) runs the projection GEMMs (query, key, value,
attention output, `dense_h_to_4h` and `dense_4h_to_h`) as FP16 GEMMs on the
checkpoint's FP16 weights, with FP32 inputs cast to FP16 and FP32 outputs. The
residual stream, the layer norms, the attention, the GELU and the output stay
FP32. The projections of the first layer stay FP32: in FP16 they moved some token
features to a cosine of 0.83 to 0.93 against the FP32 model, while FP16 in the
other 31 layers keeps the worst token above 0.996. `precision="fp32"` keeps every
operation in FP32.

TensorRT 11.5, median latency of one request, against the FP32 build:

| GPU | Build | 16 tokens | 32 tokens | 64 tokens | 512 tokens (512 profile) | Plan |
|---|---|---|---|---|---|---|
| B200 | FP32 | 9.64 ms | 9.50 ms | 12.94 ms | 75.2 ms | 9,918 MiB |
| B200 | FP16 | 2.83 ms (3.4x) | 2.58 ms (3.7x) | 2.91 ms (4.4x) | 13.0 ms (5.8x) | 5,269 MiB |
| B300 | FP32 | 9.50 ms | 9.33 ms | 12.67 ms | 78.3 ms | 9,918 MiB |
| B300 | FP16 | 2.59 ms (3.7x) | 2.48 ms (3.8x) | 2.84 ms (4.5x) | 12.5 ms (6.3x) | 5,269 MiB |

Over 4,096 next-token positions (64 Japanese Wikipedia test articles of 64 tokens)
against the Transformers FP32 model, the FP16 build has a language-model KL of
1e-5 to 9e-5 through the checkpoint's output embedding, top-1 agreement 99.8%,
perplexity 12.59 to 12.60 (FP32 12.60), and a worst token cosine of 0.9965 to
0.9992; over 8,192 positions of 512-token windows, KL 1e-5 to 4e-5 and a worst
token cosine of 0.9968 to 0.9987. No feature is non-finite.
