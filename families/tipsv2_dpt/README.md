# TIPSv2 DPT checkpoint vision features

This family builds the full vision backbone stored in `google/tipsv2-b14-dpt`
at revision `da81b552538c453432e7a1efea39737c89580424` for
`image_to_spatial_features`, FP32, batch one, and one GPU.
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

The direct test strictly loads the checkpoint's vision weights into the
unmodified upstream `image_encoder.py` from `google/tipsv2-b14` at revision
`ed1e4dc6b74bf3935ae099e9d5eb30fa96528454`. It compares all four maps for
two images at `atol=0.001`, `rtol=0.0001`. The independent input transform
is the model card's Torchvision resize and `ToTensor` path.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/tipsv2_dpt/tests --e2e-model tipsv2_dpt -q
```

Set `TRTMC_TIPSV2_DPT_MODEL_DIR` to the pinned DPT checkpoint,
`TRTMC_TIPSV2_DPT_REFERENCE_ROOT` to the pinned upstream source directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
The offline comparison can also use the pinned source from the Hugging Face cache.
Internal family CI stages the manifest's external reference file. For a public
Community GPU run, prepare the reference directory or cache the pinned source
before starting the offline comparison. Community GPU stages the checkpoint snapshot.
