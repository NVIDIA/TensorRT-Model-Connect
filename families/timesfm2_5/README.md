# TimesFM 2.5

The family builds `google/timesfm-2.5-200m-transformers` as one TensorRT forecasting graph.
The native `time_series_forecast` Task returns the median point forecast (the reference's
`mean_predictions`) for one fully observed series. The default context capacity is 512
values (`--max-sequence-length` selects another multiple of the patch length).

## Precision

The engine builds in fp16 by default; `--precision bf16` and `--precision fp32` are also
accepted. The series normalization (global, then per patch), the residual stream, the RMS
normalization statistics and the de-normalization of the forecast stay FP32 in every
precision, so the projections only see normalized values: a series around 1.5e9 stays finite.
The attention mask of a 16-bit engine is -3e4 instead of the FP32 minimum. Inputs and the
forecast output are FP32, so the runtime is the same for every precision.

TensorRT 11.5, batch 1, 512-value context, one forecast (two decoder passes for the flip
invariance), median of interleaved rounds:

| GPU | fp32 | fp16 | bf16 | Plan fp32 / fp16 |
|---|---|---|---|---|
| B200 | 3.43 ms | 1.29 ms (2.66x) | 1.56 ms | 777.8 / 390.9 MiB |
| B300 | 3.50 ms | 1.38 to 1.41 ms (2.5x) | 1.54 ms | 777.8 / 390.9 MiB |

Quality against the Transformers FP32 model (414 M4 hourly series, horizon 48; 200 sampled
M4 daily series, horizon 14; mean absolute forecast difference divided by the series' MASE
scale; MASE against the held-out values):

| Engine | Hourly difference | Hourly MASE | Daily difference | Daily MASE |
|---|---|---|---|---|
| fp32 | 0.000005 | 0.7337 | 0.000003 | 1.1429 |
| fp16 | 0.0088 to 0.0104 | 0.7337 to 0.7339 | 0.0053 to 0.0058 | 1.1429 to 1.1430 |
| bf16 | 0.0272 | 0.7337 | 0.0181 | 1.1405 |
| Transformers bf16 (reference only) | 0.150 | 0.7650 | 0.118 | 1.1464 |

No forecast of the M4 series or of eight stress series (values up to 4.2e9, steps, ramps,
an exponential, 1e-6 amplitudes) is non-finite in any engine precision.

## FP8 quantization

`--quantization fp8` (with `--precision fp16` or `bf16`; the default stays `none`) builds the
query, key and value projections and the two MLP projections of all 20 layers as FP8 W8A8
GEMMs. No FP8 checkpoint of TimesFM 2.5 exists, so the weights are quantized from the
original checkpoint while the engine builds (one scale per tensor, `max(abs(w)) / 448`) and
FP8 weights are never stored. The static input scales in `fp8_activation_scales.json` were
calibrated once with ModelOpt `FP8_DEFAULT_CFG` (max calibration) over 759 M4 weekly,
monthly, quarterly and yearly series (`calibrate_fp8_scales.py`); no projection was an
outlier (largest input scale 8.2x the median of its kind). The attention output projection,
the input and horizon residual blocks, the normalizations and the attention stay in the
engine precision. A model config without a scale table fails with a message that names the
calibration tool.

TensorRT 11.5, batch 1, 512-value context, same jobs as the table above:

| GPU | fp16 | FP8 | FP8 vs fp16 | Plan fp16 / FP8 |
|---|---|---|---|---|
| B200 | 1.29 ms | 1.37 ms | 0.94x | 390.9 / 237.7 MiB |
| B300 | 1.41 ms | 1.59 ms | 0.89x | 390.9 / 238.2 MiB |

The engine runs about 600 short kernels per forecast and the GEMMs move only 16 rows, so
the forecast is launch bound and FP8 does not make it faster; the gain is a 39% smaller plan.
Quality against the Transformers FP32 model, measured as above:

| Engine | Hourly difference | Hourly MASE | Daily difference | Daily MASE |
|---|---|---|---|---|
| fp16 | 0.0088 to 0.0104 | 0.7337 to 0.7339 | 0.0053 to 0.0058 | 1.1429 to 1.1430 |
| FP8 | 0.081 to 0.083 | 0.7409 to 0.7426 | 0.030 to 0.032 | 1.1418 to 1.1431 |

FP8 moves the forecasts about 8x more than fp16 but about half as much as running the
Transformers model in bf16, and the error against the held-out values changes by at most
1.2%. No forecast is non-finite. Variants that were measured and not chosen: with the
attention output projection too the plan is 206 MiB but the forecasts move more (hourly
0.099) and it is slower; FP8 on the MLP only keeps a 332 MiB plan (hourly 0.053).
