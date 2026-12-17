# PP-FormulaNet projected image features

This family builds the full vision encoder and multimodal projector of
`PaddlePaddle/PP-FormulaNet_plus-L_safetensors` at revision
`6cc004a8e91ea3f3819b05317f40b290cbe99c2b` for
`image_to_spatial_features`, FP32, batch one, and one GPU.
It includes all 12 local/global attention blocks, absolute and decomposed
relative positions, exact GELU MLPs, convolution/normalization neck,
two downsampling convolutions, and both projector linear layers.
The output is one `formula_features` map of shape `512 x 12 x 12`, stride 64.

The initial native path accepts 768x768 float32 RGB HWC images in `[0,1]`
whose foreground bounds span the full canvas. It verifies that the official
margin crop would preserve those bounds, quantizes pixels to uint8, and
applies the checkpoint's mean 0.7931 and deviation 0.1738. Resize, thumbnail,
and padding preserve this native-size canvas. Images requiring a margin
crop or another size are rejected. The source transform is identity.
Autoregressive formula decoding is outside this image-feature Task slice.

The direct test compares two supported images with the independent
Transformers 5.16.1 `PPFormulaNetForConditionalGeneration.model.encoder`
projector output and complete published image processor at
`atol=0.001`, `rtol=0.0001`. CPU tests compare native preprocessing and verify
that inputs requiring a margin crop are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/pp_formulanet/tests --e2e-model pp_formulanet -q
```

Set `TRTMC_PP_FORMULANET_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
The checkpoint directory must retain its published `processor_config.json`.
