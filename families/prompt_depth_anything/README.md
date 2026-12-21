# Prompt Depth Anything no-prompt depth

Install this family's build dependencies with
`python -m pip install -r families/prompt_depth_anything/requirements.txt`.

This family builds `depth-anything/prompt-depth-anything-vits-hf` at revision
`6f3768a5383d95a904ec00d2a7ca3bd186f8797e` for `monocular_depth`, fp16 by
default (`--precision fp32` is also accepted), batch one, and one GPU. It implements the complete 12-layer DINOv2 backbone,
four normalized feature taps, DPT reassembly/fusion, and sigmoid depth head.
The upstream optional `prompt_depth=None` path produces relative depth;
input depth prompts and metric depth calibration are outside this Task slice.

The native Task accepts square float32 RGB HWC images in `[0,1]`.
It preserves the published processor settings: aspect ratio, Pillow bicubic
resize to 756, ImageNet normalization, and no padding. Non-square sources
are rejected because their processor output requires a different static grid.
DINOv2 learned patch positions are interpolated from the checkpoint grid
with FP32 bicubic interpolation and `align_corners=False` at build time.
The output uses the source image dimensions and the official floating
bicubic depth projection, with coefficient -0.75 and half-pixel coordinates.

## Precision

The default build runs the backbone, neck and head in fp16 with float32 input
and output. The patch embedding, class token and position embeddings, and the
layer-norm statistics stay in fp32. Measured on TensorRT 11.5 at 756 x 756,
batch one, on 200 ImageNet validation images against the PyTorch fp32 model
(TF32 off); "nRMSE" is the RMSE divided by the reference depth range:

| GPU | fp32 ms | fp16 ms | Speed-up | Plan MiB fp32 / fp16 | fp16 correlation mean / worst | fp16 nRMSE mean / worst |
|---|---|---|---|---|---|---|
| B200 | 10.49 | 1.30 | 8.0x | 100.4 / 54.0 | 0.99998 / 0.9998 | 0.0010 / 0.0046 |
| B300 | 9.60 | 1.19 | 8.1x | 100.4 / 55.5 | 0.99998 / 0.9987 | 0.0009 / 0.0044 |

No image gave a non-finite output, and every pixel stays within 1.25x of the
reference depth. The fp16 E2E case checks correlation >= 0.999 and nRMSE <=
0.01 (measured 0.99998 and 0.0025 at worst).

## Quantization

`--quantization fp8` (fp16 recommended, fp32 accepted) quantizes the original
checkpoint at build time; no ModelOpt FP8 checkpoint exists for this model.
Only the two MLP projections (`mlp.fc1`, `mlp.fc2`) of the 12 encoder layers
are FP8: per-tensor weight scale amax / 448, and static per-tensor activation
scales calibrated once with ModelOpt `FP8_DEFAULT_CFG` (max) on 200 ImageNet
validation images and stored in `fp8_activation_scales.json` for this
checkpoint (`calibrate_fp8_scales.py` rebuilds the table). Everything else
stays in the work precision. The default stays `--quantization none`.

```bash
trtmc build <checkpoint> -o <bundle> --precision fp16 --quantization fp8
```

Measured on TensorRT 11.5 at 756 x 756, batch one, on 200 other ImageNet
validation images against the PyTorch fp32 model. "delta1" is the share of
pixels within 1.25x of the reference depth:

| GPU | fp16 ms | FP8 ms | Speed-up | Plan MiB fp16 / FP8 | FP8 correlation mean / worst | FP8 nRMSE mean / worst | FP8 delta1 mean / worst |
|---|---|---|---|---|---|---|---|
| B200 | 1.30 | 1.25 | 1.04x | 54.0 / 41.8 | 0.991 / 0.945 | 0.020 / 0.078 | 0.999 / 0.974 |
| B300 | 1.19 | 1.08 | 1.10x | 55.5 / 42.0 | 0.991 / 0.945 | 0.020 / 0.078 | 0.999 / 0.974 |

All 24 projections run FP8 GEMM kernels, and no image of the 400 used for
calibration and evaluation gave a non-finite output. The FP8 E2E case checks
correlation >= 0.97 and nRMSE <= 0.07 (measured 0.988 and 0.046 at worst);
builds with the activation scales multiplied by 0.1 or 0.3 fail it
(correlation 0.25 to 0.88, nRMSE 0.13 to 0.63).

Not quantized, by measurement on B300: adding the fused query/key/value
projection gave no speed (1.11 ms either way) and about 1.4x the depth error;
an FP8 Quantize on the attention output projection, right after the fused
attention layer, does not build on TensorRT 11.5.

The fp32 direct test compares native output to the independent Transformers 5.2
model and processor at `atol=0.001`, `rtol=0.0001` for two square image sizes,
without overriding processor defaults. CPU tests compare both native image
preprocessing and floating depth projection to their independent references.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/prompt_depth_anything/tests --e2e-model prompt_depth_anything -q
```

Set `TRTMC_PROMPT_DEPTH_ANYTHING_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
