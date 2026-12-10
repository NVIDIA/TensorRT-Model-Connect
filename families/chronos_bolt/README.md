# Chronos-Bolt

This family builds Chronos-Bolt forecasters (`amazon/chronos-bolt-tiny` in the
manifests; mini, small and base build from the same code path) for
`series_to_quantile_forecast` as one TensorRT engine: a T5 encoder-decoder, batch 1,
context 2048, fp32 (default) or fp16, and FP8 on the fp16 graph
(`quantization=fp8`, see below).

Rebuild bundles whose header declares the retired `time_series_forecast` task.
The current provider and public C11 and C++17 clients use
`series_to_quantile_forecast`. The four-rank profile stores the same complete
forecast engine in each rank's plan section. Each rank returns all quantiles
and horizon steps for the input series.

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint at build
time. The default build is unchanged (fp32, no quantization). FP8 with fp32, with
`fp32_layers` and with an already quantized checkpoint (`hf_quant_config.json`,
`quantization_config` or `weight_scale` tensors) is refused, and so is a model
config without calibrated scales.

```sh
trtmc build amazon/chronos-bolt-tiny -o chronos-bolt-tiny-fp8.bundle \
    --revision a0e552de83495b5c28c14c71c374f3e33280b340 \
    --task series_to_quantile_forecast --precision fp16 --quantization fp8
```

### Recipe

No FP8 or NVFP4 checkpoint of Chronos-Bolt exists on the Hub (only the fp32
checkpoints and community ONNX exports), and no official quantization config
exists for it. Each quantized linear is built as
`input -> Quantize(FP8) -> Dequantize(fp16) -> MatMul`, with the weight
`FP8 constant -> Dequantize(fp16)`.

| Choice | Decision |
|---|---|
| Quantized | encoder self-attention q/k/v (one shared input scale) and feed-forward `wi`, `wo`; decoder cross-attention k/v (one shared input scale) and feed-forward `wi`, `wo` (tiny and mini 24, small 36, base 72 modules) |
| Not quantized | attention output `o` (an FP8 Quantize right after the fused attention does not build on TensorRT 11.4), decoder self-attention and cross-attention q (one row), patch embedding, quantile head, norms, attention, instance normalization |
| Weight scale | per tensor, amax / 448, at build time (FP8 weights are not stored) |
| Activation scale | static, per tensor; ModelOpt `FP8_DEFAULT_CFG` (max calibration) on 512 windows of `monash_electricity_hourly` and `m4_daily` (`autogluon/chronos_datasets` revision `eeecad0b82a8c237e212ce6f8d1abecb513e2cec`, seed 0), not the evaluation data; stored in `fp8_activation_scales.json` for tiny, mini, small and base, keyed by the model config and two weight sums |
| Outlier rule | a projection whose input scale is above 20x the median of the same projection in the other blocks is stored as `null` and stays fp16; none in the four models |
| Dequantize type | fp16 (no non-finite value); the remaining fp16 matmuls keep their fp32 accumulation |

### Results

TensorRT 11.4.0.106, batch 1, CUDA graph replay, median of 21 interleaved rounds,
ms; B200 / B300. The default build is fp32.

| Model | fp32 (default) | fp16 | FP8 | FP8 vs fp32 | FP8 vs fp16 | plan fp32 / fp16 / FP8 (MiB) |
|---|---|---|---|---|---|---|
| tiny (manifest) | 0.372 / 0.356 | 0.228 / 0.230 | 0.237 / 0.233 | 1.57x / 1.52x | 0.96x / 0.99x | 34.1 / 17.7 / 12.5 |
| mini | 0.492 / 0.514 | 0.287 / 0.268 | 0.283 / 0.271 | 1.74x / 1.90x | 1.01x / 0.99x | 82.5 / 42.0 / 29.4 |
| small | 1.018 / 0.982 | 0.436 / 0.459 | 0.420 / 0.412 | 2.42x / 2.38x | 1.04x / 1.11x | 183.7 / 92.9 / 61.5 |
| base | 2.554 / 2.497 | 0.985 / 0.947 | 0.928 / 0.900 | 2.75x / 2.77x | 1.06x / 1.05x | 786.0 / 394.9 / 253.2 |

Quality against the original fp32 model (`ChronosBoltPipeline`), all 414 M4
hourly (horizon 48) and 862 traffic (horizon 24) series, not used for
calibration; MASE with the median quantile (season 24), WQL over 9 quantiles.
Deviation is the mean absolute difference to the reference forecast divided by
the MASE scale of each series. B200; B300 gives the same numbers within 0.0001.

| Model | Data | Reference MASE / WQL | fp16 MASE / WQL | FP8 MASE / WQL | deviation fp16 / FP8 |
|---|---|---|---|---|---|
| tiny | M4 hourly | 0.9313 / 0.02103 | 0.9312 / 0.02103 | 0.9276 / 0.02097 | 0.0039 / 0.067 |
| tiny | traffic | 0.8835 / 0.2575 | 0.8837 / 0.2575 | 0.8795 / 0.2563 | 0.0007 / 0.014 |
| mini | M4 hourly | 0.9227 / 0.02439 | 0.9227 / 0.02440 | 0.9254 / 0.02428 | 0.0036 / 0.041 |
| mini | traffic | 0.8357 / 0.2436 | 0.8356 / 0.2435 | 0.8326 / 0.2428 | 0.0007 / 0.011 |
| small | M4 hourly | 0.8665 / 0.02034 | 0.8668 / 0.02034 | 0.8700 / 0.02056 | 0.0035 / 0.042 |
| small | traffic | 0.8603 / 0.2519 | 0.8604 / 0.2519 | 0.8626 / 0.2526 | 0.0007 / 0.010 |
| base | M4 hourly | 0.8365 / 0.02532 | 0.8366 / 0.02532 | 0.8380 / 0.02544 | 0.0035 / 0.033 |
| base | traffic | 0.7845 / 0.2315 | 0.7845 / 0.2315 | 0.7845 / 0.2314 | 0.0007 / 0.009 |

MASE and WQL stay within 0.5% of the reference (some better, some worse), but
the forecast moves about 10x to 20x more than with fp16. No non-finite forecast
on the 1276 held-out series and 12 stress series (constant, one or eight observed values,
levels scaled by 1e7 and 1e-7, spikes, a level shift, a random walk, noise, half
missing) for any model. TensorRT 11.1
(B200) builds the FP8 engines with no non-finite forecast.

### Test

The premerge case `chronos-bolt-tiny-official-fp8` checks the forecast of the
manifest input against the reference pipeline with a relative L2 bound of 3.5e-4
and a pointwise bound of 0.085 (FP8: 2.0e-4 and 0.053 on B200 and B300). Builds
with the activation scales multiplied by 0.1 (1.6e-3, 0.51) and 0.3 (5.9e-4, 0.12)
fail it. Scales x3 give 8.6e-5 and 0.027 and pass: in e4m3, larger scales only lose
resolution near zero.

### NVFP4 (not tried)

At batch 1 the GEMMs have 129 rows or fewer and the time is bound by kernel
count, not by weight reads. FP8 already shows that halving the weight bytes
gives 0% to 11% over fp16, so 4-bit weights cannot pay here.
