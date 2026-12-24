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

The premerge cases compare every native logit against the Transformers Donut-Swin encoder, average pooler and the checkpoint author's linear classification head. The FP32 cases keep the 1e-3 logit bound; the fp16 cases (`donut-irs-form-1040-fp16`, `donut-irs-schedule-c-fp16`) use 0.1 (measured 0.008 and 0.003 at most on B200 and B300). All cases also require the reference class and the expected form type. The displayed inputs are blank IRS forms. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for their provenance.
