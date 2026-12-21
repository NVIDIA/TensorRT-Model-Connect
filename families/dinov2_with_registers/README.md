# DINOv2 with registers

This family builds `Dinov2WithRegistersModel` image-feature extractors
(`facebook/dinov2-with-registers-base` in the manifests) as one TensorRT engine
for the `image_to_token_and_pooled_features` task. One forward pass returns the
final hidden rows: the class row (the pooled vector), the register rows and the
patch rows, all unnormalized. Batch is 1, input 224 pixels.

The default precision is fp16: the encoder layers run in fp16, while the patch
embedding, the class and register tokens, the position table, the layer-norm
statistics and the engine I/O stay float32. `--precision fp32` builds full
float32 GEMMs (TF32 off).

## Quantization

`--quantization fp8` quantizes the original checkpoint at build time; FP8
weights are never stored. Query, key, value, the attention output projection,
`mlp.fc1` and `mlp.fc2` of every layer get per-tensor FP8 weights
(amax / 448, floor 2^-24) and static activation scales from
`fp8_activation_scales.json`, calibrated with ModelOpt `FP8_DEFAULT_CFG` (max)
on the first 200 ImageNet validation images of `clip-benchmark/wds_imagenet1k`
(`calibrate_fp8_scales.py`). The patch convolution, embeddings, registers, layer
norms, LayerScale, GELU and the attention matmuls are not quantized. FP8 builds
on the fp16 graph (fp16 Dequantize) and on the fp32 graph.

dinov2-with-registers-base, batch 1, TensorRT 11.4, engine call (median of 7
interleaved runs) and plan size:

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp32 | 2.230 ms | 2.122 ms | 327.9 MiB |
| fp16 (default) | 0.441 ms | 0.482 ms | 166.2 MiB |
| fp16 + FP8 | 0.422 ms (1.04x) | 0.390 ms (1.24x) | 87.4 MiB |
| fp32 + FP8 | 0.663 ms | 0.630 ms | 86.4 MiB |

Quality on 5,000 held-out ImageNet validation images (images 200 to 5199,
disjoint from calibration), leave-one-out 20-NN classification on the class
row against the float32 PyTorch model:

| Build | kNN top-1 | Same prediction as PyTorch | Class-row cosine (mean / min) |
|---|---|---|---|
| PyTorch fp32 | 86.72 | - | - |
| fp32 engine | 86.72 | 100.00 % | 1.000000 / 1.000000 |
| fp16 engine | 86.78 | 99.90 % | 0.999986 / 0.999930 |
| fp16 + FP8 engine | 86.62 | 99.10 % | 0.996389 / 0.981968 |

No build gives a non-finite value on the held-out images or on flat, noise and
checkerboard inputs.
