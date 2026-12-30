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


## FP8 study (not shipped)

No FP8 or NVFP4 checkpoint of PP-FormulaNet is published, so FP8 was studied by
quantizing the original checkpoint while building the fp16 engine (code kept outside
the repository). Recipe (public ViT recipe of ModelOpt): per-tensor weight scale
`amax / 448` at build time and a static per-tensor input scale (max of
`abs(input)` / 448 over 160 rendered formulas) for the query/key/value, attention output
and both MLP projections of the 12 encoder blocks; fp16 Dequantize. The plan inspector
shows 48 FP8 GEMMs. TensorRT 11.5, one 768x768 image, CUDA graph, compared with the
fp16 default on the quality set above:

| Build | B200 | B300 | Plan | Feature error (relative L2, mean / largest) | Greedy decode equal to FP32 (token edit rate) |
|---|---|---|---|---|---|
| fp16 (default) | 2.65 ms | 2.76 ms | 195 MiB | 0.003 / 0.010 | 47 / 48 (0.03%) |
| FP8, all four projections | 2.57 ms (1.03x) | 2.46 ms (1.12x) | 116 MiB | 0.054 / 0.120 | 25 / 48 (3.4%) |
| FP8, MLP projections only | 2.60 ms (1.02x) | 2.49 ms (1.11x) | 143 MiB | 0.042 / 0.103 | 24 to 27 / 48 (3.4% to 3.6%) |

No non-finite feature. Not shipped: FP8 changes the decoded LaTeX of about half the
formulas (one token in 30 differs) for a 3% to 12% faster encoder; the error is the
same with the attention projections left in fp16, so it is not one sensitive projection.
NVFP4 was not tried (it is lossier than FP8).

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
