# Donut IRS Tax Docs Classifier

This family runs [hsarfraz/donut-irs-tax-docs-classifier](https://huggingface.co/hsarfraz/donut-irs-tax-docs-classifier) through the `image_to_class_scores` Task and the `trtmc classify` CLI. It returns 22 FP32 logits in checkpoint label order. The one-image TensorRT engine uses the pinned checkpoint's 2560 × 1920 input and native FP32 weights.

The runtime resizes decoded RGB images to the fixed input dimensions with Lanczos, following the model card, and applies the checkpoint's normalization. Shifted windows, patch merging and the document classification head are owned by the family.

## Precision

The plan builds in fp16 by default; `--precision fp32` builds the previous FP32 plan (TF32 off). In fp16 the Swin encoder runs in fp16: patch projection, layer norms, window attention (scores, relative position bias, shift mask, softmax), MLP and patch merging. The average pooling and the classification head run in FP32, and the input pixels and the logits are FP32 in both precisions. A weight beyond the fp16 range fails the build.

TensorRT 11.5, batch 1, medians of 7 interleaved rounds of 10 runs (engine = CUDA graph replay; request = pinned copy of the 59 MB FP32 input, engine and logit copy to the host); 103 pages (101 IRS form pages not used for FP8 calibration, see `calibrate_fp8_scales.py`, and the two test forms), logits against the Transformers FP32 encoder with the checkpoint author's head:

| Item | FP32 | fp16 (default) |
|---|---|---|
| Engine B200 / B300 | 62.7 / 60.2 ms | 6.14 / 7.75 ms (10.2x / 7.8x) |
| Request B200 / B300 | 64.0 / 61.4 ms | 7.34 / 8.89 ms (8.7x / 6.9x) |
| Plan size | 296.6 MiB | 159.3 to 161.6 MiB |
| Top class equal to Transformers | 100% | 100% |
| Mean KL to Transformers / largest logit error | below 1e-8 / 4e-6 | 2e-7 / 0.023 |
| Non-finite logits (also zero, constant and noise inputs) | 0 | 0 |

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) self-quantizes the original checkpoint at build time; the default stays `--quantization none`. No FP8 or NVFP4 checkpoint of this model exists on the Hub, and no official quantization config.

| Choice | Decision |
|---|---|
| Quantized | all 83 encoder linears: the fused query/key/value projection, the attention output projection, `intermediate.dense` and `output.dense` of the 20 Swin blocks, and the 3 patch-merging reductions, with an FP8 weight and a static FP8 input |
| fp16 / FP32 | patch projection, layer norms, attention matmuls and softmax, GELU (fp16); pooling and classification head (FP32), as in the fp16 engine |
| Weight scale | per tensor, `amax / 448` of the original weight (of the fused weight for query/key/value), at build time; FP8 weights are not stored |
| Activation scale | static, per tensor; ModelOpt `FP8_DEFAULT_CFG` (max calibration) over 102 IRS form pages (`calibrate_fp8_scales.py`), stored in `fp8_activation_scales.json` for this checkpoint; query, key and value share their input, so the fused projection takes the largest of their three scales. No scale is above 20x the median of its kind |
| Dequantize type | fp16 |
| Refused | FP32 precision, another checkpoint (no scales), an already quantized checkpoint, other `--quantization` values |

TensorRT 11.5, same timing and the same 103 pages as in [Precision](#precision):

| Item | fp16 (default) | FP8 |
|---|---|---|
| Engine B200 / B300 | 6.14 / 7.75 ms | 5.79 / 5.75 ms (1.06x / 1.35x) |
| Request B200 / B300 | 7.34 / 8.89 ms | 7.05 / 7.00 ms (1.04x / 1.27x) |
| Plan size | 159.3 to 161.6 MiB | 92.5 MiB (-42%) |
| Top class equal to Transformers | 100% | 100% |
| Mean KL to Transformers / largest logit error | 2e-7 / 0.023 | 3.3e-4 to 4.0e-4 / 0.49 |
| Non-finite logits (also zero, constant and noise inputs) | 0 | 0 |

The plan inspector shows 146 layers that read or write FP8 (the 83 GEMMs and the Quantize layers in front of them). Quantizing only the MLP (40 linears) or only the attention projections (40) gave 116.5 and 139.8 MiB and less speed; all linears is the smallest and fastest plan at the same top class. On B300 the fp16 engine is slower than on B200 (7.75 vs 6.14 ms in two jobs) while the FP8 engine is not, so the FP8 gain is larger there. NVFP4 was not measured.

The premerge FP8 cases (`donut-irs-form-1040-fp8`, `donut-irs-schedule-c-fp8`) build the FP8 bundle and run the native runtime with a 0.6 logit bound (measured 0.24 to 0.25 on B200 and B300) and the same class checks. With every activation scale x0.3 the largest logit error is 2.2 and 0.93, with x0.1 27 and 15: both fail.

The premerge cases compare every native logit against the Transformers Donut-Swin encoder, average pooler and the checkpoint author's linear classification head. The FP32 cases keep the 1e-3 logit bound; the fp16 cases (`donut-irs-form-1040-fp16`, `donut-irs-schedule-c-fp16`) use 0.1 (measured 0.008 and 0.003 at most on B200 and B300); the FP8 cases are described above. All cases also require the reference class and the expected form type. The displayed inputs are blank IRS forms. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for their provenance.
