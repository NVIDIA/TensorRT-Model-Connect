# TIPSv2 DPT checkpoint vision features

This family builds the full vision backbone stored in `google/tipsv2-b14-dpt`
at revision `da81b552538c453432e7a1efea39737c89580424` for
`image_to_spatial_features`, fp16 (default) or fp32, batch one, and one GPU.
It implements all 12 vision blocks, the class and register tokens,
learned positions, exact GELU MLPs, learned residual layer scales, and
normalization of the four configured feature taps. The result contains
`stage3`, `stage6`, `stage9`, and `stage12`, each `768 x 32 x 32`, stride 14.
Class and register tokens participate in attention and are removed from
spatial maps after normalization. DPT task heads are outside this slice.

The native Task accepts only 448x448 float32 RGB HWC source images in `[0,1]`.
It quantizes to uint8 and rescales to `[0,1]`, without normalization.
At this size the published bilinear resize preserves dimensions, and
the source-to-processed transform is identity. Other image sizes are rejected.

## Precision

The default engine computes in fp16: the patch convolution, all 12 blocks
(one fused fp16 attention kernel per block) and the tap normalization. The
exact GELU runs in fp32 between two casts; on B300 that is faster than an
fp16 GELU (0.61 against 0.71 ms) and on B200 the two are within 3%. The
engine still reads float32 pixels and writes float32 maps, so the runtime and
the bundle format are the same at both precisions. `--precision fp32` builds
the float32 engine. The largest residual value measured on COCO images is
about 3e2, far inside the fp16 range.

TensorRT 11.5, one image, CUDA graph, engine time:

| GPU | fp32 | fp16 | Speedup | Plan |
|---|---|---|---|---|
| B200 | 6.23 ms | 0.69 ms | 9.0x | 330 -> 167 MiB |
| B300 | 6.02 ms | 0.61 ms | 9.8x | 330 -> 167 MiB |

Against the float32 reference on 128 COCO val2017 images, the fp16 maps have
relative L2 error 0.76% to 0.83% (mean per stage, worst image 2.1%) and no
non-finite value. Fed with the reference class tokens, the checkpoint's own
DPT depth head moves by 0.08% (mean absolute relative depth difference, worst
image 0.27%) and its ADE20K segmentation head keeps the reference class on
99.85% of the pixels (worst image 99.0%), on both GPUs.

The fp32 E2E case is the structural gate (`atol=0.001`, `rtol=0.0001`). The
fp16 case is gated by the largest absolute error (0.2), the relative L2 error
of each map (0.02) and the smallest per-position cosine over the channels
(0.998); measured at most 0.067 and 0.0085, and at least 0.99959.

## Tests

The direct test strictly loads the checkpoint's vision weights into the
unmodified upstream `image_encoder.py` from `google/tipsv2-b14` at revision
`ed1e4dc6b74bf3935ae099e9d5eb30fa96528454`. It compares all four maps for
two images, at `atol=0.001`, `rtol=0.0001` for the fp32 case and with the
gates above for the fp16 case. The independent input transform
is the model card's Torchvision resize and `ToTensor` path.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/tipsv2_dpt/tests --e2e-model tipsv2_dpt -q
```

Set `TRTMC_TIPSV2_DPT_MODEL_DIR` to the pinned DPT checkpoint,
`TRTMC_TIPSV2_DPT_REFERENCE_ROOT` to the pinned upstream source directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
For a local run without a reference directory, cache the pinned source in
Hugging Face before starting the offline comparison. Community GPU and internal
family CI stage the manifest's pinned external reference file before running
the test offline.
