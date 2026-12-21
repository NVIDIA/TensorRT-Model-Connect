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
