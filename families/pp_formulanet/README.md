# PP-FormulaNet projected image features

This family builds the full vision encoder and multimodal projector of
`PaddlePaddle/PP-FormulaNet_plus-L_safetensors` at revision
`6cc004a8e91ea3f3819b05317f40b290cbe99c2b` for
`image_to_spatial_features`, fp16 by default (FP32 with `--precision fp32`),
batch one, and one GPU.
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

## Precision

| Build | Engine | Input and output |
|---|---|---|
| `--precision fp16` (default) | every weight, activation and layer norm in fp16 | FP32 pixels in, FP32 `formula_features` out |
| `--precision fp32` | FP32 with TF32 off | same |

Measured with TensorRT 11.5 on one 768x768 image (median of 300 runs, CUDA graph):

| Item | FP32 | fp16 (default) |
|---|---|---|
| B200 engine time (CUDA graph / eager) | 13.36 / 13.54 ms | 2.65 / 2.76 ms (5.0x) |
| B300 engine time (CUDA graph / eager) | 12.81 / 12.90 ms | 2.76 / 2.86 ms (4.6x) |
| Plan size | 374 MiB | 195 to 196 MiB |
| Feature error vs Transformers FP32 (relative L2, mean / largest) | 1e-6 / 2e-6 | 0.003 / 0.010 |
| Greedy LaTeX decode equal to Transformers FP32 (Transformers decoder on the engine features) | 48 / 48 | 47 / 48 (token edit rate 0.03%) |

Quality set: 48 formulas rendered with matplotlib mathtext and the two random-pixel
E2E images; no non-finite feature in either precision.

The direct test compares two supported images with the independent
Transformers 5.16.1 `PPFormulaNetForConditionalGeneration.model.encoder`
projector output and complete published image processor: FP32 at
`atol=0.001`, `rtol=0.0001`; fp16 by the whole-map relative error (at most 0.02)
and cosine (at least 0.9995). CPU tests compare native preprocessing and verify
that inputs requiring a margin crop are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/pp_formulanet/tests --e2e-model pp_formulanet -q
```

Set `TRTMC_PP_FORMULANET_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
The checkpoint directory must retain its published `processor_config.json`.
