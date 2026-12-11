# RF-DETR backbone spatial features

This family builds the checkpoint-owned windowed DINOv2 backbone from
`Roboflow/rf-detr-base` at revision
`7b95b089788e6c7db56d5ea9b0a07ca08ea6ac0a` for
`image_to_spatial_features`, FP32, batch one, and one GPU.
It returns the configured normalized `stage2`, `stage5`, `stage8`, and
`stage11` maps, each `384 x 40 x 40` with stride 14.
The graph preserves local window batches, one class token per window,
global attention across the concatenated windows, learned layer scales,
and FP32 antialiased bicubic interpolation of learned patch positions.

The native Task accepts only 560x560 float32 RGB HWC images in `[0,1]`.
At this resolution the checkpoint's complete image processor preserves
dimensions and applies ImageNet normalization without effective padding.
The runtime quantizes source pixels to uint8 before normalization.
The source-to-processed transform is identity. Other image dimensions,
the detector's scale projector, decoder, and detection heads are outside
this backbone feature slice.

The direct test strictly loads the pinned checkpoint's backbone subset into
an independent Transformers 5.16.1 `RfDetrDinov2Backbone` and compares all
four maps for two images at `atol=0.001`, `rtol=0.0001`.
A CPU test separately compares native preprocessing with the official
Torchvision processor defaults.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/rf_detr/tests --e2e-model rf_detr -q
```

Set `TRTMC_RF_DETR_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
