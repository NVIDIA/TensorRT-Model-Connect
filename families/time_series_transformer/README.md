# Time Series Transformer Tourism Monthly

This family implements the `conditional_time_series_forecast` Task for
[huggingface/time-series-transformer-tourism-monthly](https://huggingface.co/huggingface/time-series-transformer-tourism-monthly)
at revision `2a40ad41f6ffe61e7bef6099b08c6c2fce36ac35`.

The FP32 TensorRT profile forecasts 24 steps for one univariate monthly
series. It takes 61 historical values, 61 rows of past time features, 24 rows
of known future time features, one integer category from 0 to 365, and one
static real feature. Each time feature row contains two values. Preserve the
checkpoint's feature meanings and chronology when constructing the request.
An optional binary `observed_mask` marks missing values, which must be zero
filled before submission.

Each step feeds the Student-T head's conditional mean into subsequent lag
features. The result is a deterministic point forecast. The builder accepts
the safetensors format and the fixed, single-device FP32 profile.

```bash
python -m tensorrt_model_connect build /path/to/checkpoint \
  -o forecast.bundle --family time_series_transformer \
  --task conditional_time_series_forecast --precision fp32 --max-sequence-length 61
trtmc forecast-conditioned forecast.bundle --input request.json --runtime-root /path/to/runtime
```

The request JSON fields are `past_values`, `past_time_features`,
`future_time_features`, `static_categorical_features`, `static_real_features`,
and optionally `observed_mask`. Matrices use nested arrays and static features
use one-element arrays. The response contains `values` and `shape: [24]`.

The family E2E cases compare native forecasts to the pinned Transformers
checkpoint on seasonal history and on a high-magnitude series with missing
observations. They record the exact request contents and both forecasts.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds FP32 only.

- The checkpoint has 30,537 weights (about 0.12 MB in FP32). The model width
  is 26, with two encoder and two decoder layers, two attention heads and a
  feed-forward width of 32.
- The largest matrix product has at most 61 rows (the history) and 32 columns,
  far below the size where an FP8 GEMM is faster than an FP32 one. The 24
  forecast steps run one after another, so the engine time is many small
  kernel launches, normalizations and elementwise operations that FP8 does
  not change.
- NVFP4: 4-bit weights save at most the weight reads, which are already about
  0.1 MB per forecast.
