# Prompt Depth Anything no-prompt depth

Install this family's build dependencies with
`python -m pip install -r families/prompt_depth_anything/requirements.txt`.

This family builds `depth-anything/prompt-depth-anything-vits-hf` at revision
`6f3768a5383d95a904ec00d2a7ca3bd186f8797e` for `monocular_depth`, FP32,
batch one, and one GPU. It implements the complete 12-layer DINOv2 backbone,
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

The direct test compares native output to the independent Transformers 5.2
model and processor at `atol=0.001`, `rtol=0.0001` for two square image sizes,
without overriding processor defaults. CPU tests compare both native image
preprocessing and floating depth projection to their independent references.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/prompt_depth_anything/tests --e2e-model prompt_depth_anything -q
```

Set `TRTMC_PROMPT_DEPTH_ANYTHING_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
