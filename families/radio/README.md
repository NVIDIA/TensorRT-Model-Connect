# C-RADIO image feature extraction

This family builds [NVIDIA C-RADIO](https://huggingface.co/nvidia/C-RADIO)
at revision `c3ab05bfe0a70819f9af060dfb0424d12eaf03a4` as a single TensorRT
engine, fp16 by default (see Precision). The engine accepts one 432 × 432 RGB
image. Resize or crop inputs to that size before submitting a request. The SDK
accepts contiguous HWC float32 RGB in [0, 1].

- `image_to_token_and_pooled_features` returns both outputs in one call.
- `image_to_token_features` returns a row-major 27 × 27 patch grid with
  1,280 features per patch.
- `image_to_pooled_features` returns the three teacher CLS representations
  concatenated in checkpoint order, for a 3,840-element vector.

The engine applies the checkpoint's input conditioning and aligned absolute
positional embeddings. The patch output excludes all class and register tokens.
The paired output is the default task. The E2E test compares both outputs
against the pinned official PyTorch implementation.

## Precision

`--precision fp16` (the default) runs the projections, the attention, the GELU
and the MLP norm output in float16. The residual stream, the layer-norm
statistics, the input conditioning, the patch convolution and the position
table stay float32, and the engine input and outputs are float32 at every
precision, so the runtime and the SDK are unchanged. `--precision fp32` keeps
the float32 engine (TF32 off). Both use builder optimization level 3.

TensorRT picks fp16-accumulating GEMM kernels for many projections. With a
float16 residual stream, 2 of 4 builds were 4.2% off the reference on the
pooled features of 1 of 128 COCO images; with the float32 residual stream the
worst image is 0.8% to 1.2% (5 builds) at the same speed.

TensorRT 11.5, batch 1, CUDA graph, 432 × 432:

| GPU | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 27.69 ms | 2.39 ms | 11.6x |
| B300 | 24.93 ms | 2.72 ms | 9.2x |

The plan shrinks from 2413 to 1219 MiB. Against the float32 PyTorch reference
on 128 COCO val2017 images (shortest edge 432, centre crop), the fp16 patch
features have mean cosine 0.99998 and mean relative L2 error 0.4% (B200) to
0.7% (B300), worst image 1.2%; no non-finite output. Leave-one-out 20-NN
top-1 on 2,999 ImageNet validation images (the first 60 classes) with the
pooled features is 87.16% (B200) and 87.20% (B300), against 87.23% for the
reference. The fp16 E2E case gates cosine >= 0.9999 and relative L2 <= 0.015
(measured 0.3% to 0.6%); the fp32 case keeps its tighter gate.
