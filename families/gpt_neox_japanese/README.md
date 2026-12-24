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
token cosine of at least 0.99, and the FP8 build at `atol=1.0` and 0.97. Raw
Japanese tokenization, vocabulary scores, KV caching, and generation are
outside this Task slice.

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

## FP8

`quantization="fp8"` (with `precision="fp16"`) quantizes the original FP16 checkpoint while the
engine is built (no FP8 checkpoint of this model exists). From layer 3 on, the query/key/value,
attention output, `dense_h_to_4h` and `dense_4h_to_h` projections run as FP8 GEMMs: per-tensor
weight scale `max(abs(weight)) / 448` (the query, key and value weights each have their own) and
a static per-tensor input scale from ModelOpt `FP8_DEFAULT_CFG` max calibration over Japanese
Wikipedia validation text, stored in `fp8_activation_scales.json`. The Dequantize layers and
the GEMM output are FP16. The first three layers keep the FP16 build's projections (layer 0
FP32): quantizing them too moved some token features to a cosine of 0.78 against the FP32
model. Other model configs need a new table from `calibrate_fp8_scales.py`; the build refuses
them until then.

TensorRT 11.5, median latency of one request, against the FP16 build:

| GPU | Build | 16 tokens | 32 tokens | 64 tokens | 512 tokens (512 profile) | Plan |
|---|---|---|---|---|---|---|
| B200 | FP16 | 2.62 ms | 2.52 ms | 2.88 ms | 13.0 ms | 5,269 MiB |
| B200 | FP8 | 2.24 ms (1.17x) | 2.15 ms (1.17x) | 2.48 ms (1.16x) | 12.1 ms (1.08x) | 3,099 MiB |
| B300 | FP16 | 2.61 ms | 2.42 ms | 2.78 ms | 12.7 ms | 5,269 MiB |
| B300 | FP8 | 2.12 ms (1.23x) | 2.04 ms (1.19x) | 2.37 ms (1.17x) | 11.5 ms (1.10x) | 3,099 MiB |

Over the same 4,096 positions against the Transformers FP32 model, the FP8 build has KL 0.0048
to 0.0049, top-1 agreement 96.5% to 96.7%, perplexity 12.70 (FP32 12.60) and a worst token
cosine of 0.972 to 0.977; over 8,192 positions of 512-token windows, KL 0.0038 to 0.0039,
top-1 96.8% to 96.9% and a worst token cosine of 0.956 to 0.964. No feature is non-finite.
