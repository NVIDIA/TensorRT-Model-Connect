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
