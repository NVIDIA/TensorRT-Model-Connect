# RF-DETR backbone spatial features

This family builds the checkpoint-owned windowed DINOv2 backbone from
`Roboflow/rf-detr-base` at revision
`7b95b089788e6c7db56d5ea9b0a07ca08ea6ac0a` for
`image_to_spatial_features`, batch one, and one GPU, in fp16 by default.
It returns the configured normalized `stage2`, `stage5`, `stage8`, and
`stage11` maps, each `384 x 40 x 40` with stride 14.
The graph preserves local window batches, one class token per window,
global attention across the concatenated windows, learned layer scales,
and FP32 antialiased bicubic interpolation of learned patch positions.

## Precision

The default precision is fp16: the encoder runs in fp16 and the four maps are cast to
float32. `--precision fp32` builds the previous float32 engine (TF32 off). The engine
input and outputs are float32 in both precisions.

| GPU (TensorRT 11.5, batch 1, CUDA graph) | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 2.81 ms | 0.49 ms | 5.8x |
| B300 | 2.66 ms | 0.49 ms | 5.4x |

The plan shrinks from 79 to 41 MiB. On 200 COCO val2017 images (every 12th row of the
first `detection-datasets/coco` validation shard) the fp16 maps have a cosine of at least
0.99995 to the PyTorch FP32 backbone. Fed into the Transformers RF-DETR detector in place of
its own backbone output, they give COCO AP 0.598 (PyTorch FP32: 0.596), and 983 to 985 of
the 989 PyTorch detections above score 0.5 are found again (same class, mean IoU 0.999).
No non-finite output.

The native Task accepts only 560x560 float32 RGB HWC images in `[0,1]`.
At this resolution the checkpoint's complete image processor preserves
dimensions and applies ImageNet normalization without effective padding.
The runtime quantizes source pixels to uint8 before normalization.
The source-to-processed transform is identity. Other image dimensions,
the detector's scale projector, decoder, and detection heads are outside
this backbone feature slice.

The direct test strictly loads the pinned checkpoint's backbone subset into
an independent Transformers 5.16.1 `RfDetrDinov2Backbone` and compares all
four maps for two images: the fp32 case at `atol=0.001`, `rtol=0.0001`, the
fp16 case by the cosine and largest error bounds in its manifest.
A CPU test separately compares native preprocessing with the official
Torchvision processor defaults.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/rf_detr/tests --e2e-model rf_detr -q
```

Set `TRTMC_RF_DETR_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
