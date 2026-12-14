# SLANet complete image backbone features

This family builds the image backbone of `PaddlePaddle/SLANet_plus_safetensors`
at revision `e44d12b3fe695792170dd46623075f63d8544461` for
`image_to_spatial_features`, FP32, batch one, and one GPU.
It includes the complete PP-LCNet-1x encoder, squeeze-excitation blocks,
and all CSP-PAN channel projections, top-down fusion, and bottom-up fusion.
BatchNorm uses the checkpoint's running statistics. The output is one
`table_features` map of shape `96 x 16 x 16`, with stride 32.
The 488-pixel input and convolution padding produce a ceiling-sized grid.

The native Task accepts only 488x488 float32 RGB HWC images in `[0,1]`.
At this size the complete SLANeXt image processor preserves dimensions,
applies ImageNet normalization, and introduces no effective padding.
Native pixels are quantized to uint8 before normalization, and the
source-to-processed transform is identity. Other source sizes and the
recognizer's autoregressive table structure/location heads are outside
this image-feature slice.

The direct test loads the independent Transformers 5.16.1
`SLANetForTableRecognition`, invokes its complete image backbone, and
compares two images at `atol=0.001`, `rtol=0.0001`. A CPU test separately
compares the native preprocessing result to the official processor.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/slanet/tests --e2e-model slanet -q
```

Set `TRTMC_SLANET_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
