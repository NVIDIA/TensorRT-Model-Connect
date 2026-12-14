# Autoformer Tourism Monthly

The family builds [huggingface/autoformer-tourism-monthly](https://huggingface.co/huggingface/autoformer-tourism-monthly) as a single-GPU FP32 TensorRT bundle for `series_to_point_forecast`. The output is the Student-t forecast mean for the next 24 months.

Supply exactly 61 consecutive monthly float32 values, oldest first. An optional binary observed mask identifies missing observations. The runtime zero-fills their values before scaling and lag extraction. Set `series_id` to the checkpoint's zero-based training-series category (0–365), `last_month` to the final calendar month (1–12), and `series_age` to the number of months from the series start through that observation. The family derives the monthly and log-age covariates from these controls.

```bash
trtmc forecast autoformer-tourism-monthly.bundle --input history.f32 \
  --set series_id=0 --set last_month=12 --set series_age=73
```

The graph implements circular delay correlation, top-k delay aggregation, and seasonal/trend decomposition. The family tests compare the native forecast to the distribution mean from Hugging Face Transformers with the same history and covariates.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family, which builds fp32 only. The model is very small: about
0.28M parameters (a 1.1 MB fp32 checkpoint file), with `d_model` 64, a
feed-forward width of 32, and four encoder and four decoder layers. With GEMMs
at most 64 wide on 61 input months and 24 forecast months, and weights of about
1.1 MB, the call is not bound by weight reads or GEMM math, so FP8 or NVFP4
GEMMs would not change the latency.
