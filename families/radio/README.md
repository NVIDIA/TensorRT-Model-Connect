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

## FP8 quantization

`--quantization fp8` (with `--precision fp16`) quantizes the original
checkpoint at build time; no ModelOpt FP8 checkpoint exists for C-RADIO. The
fused query/key/value projection (three matmuls sharing one input scale), the
attention output projection, `mlp.fc1` and `mlp.fc2` of blocks 1 to 26 get
per-tensor FP8 weights (amax / 448) and static per-tensor activation scales
from `fp8_activation_scales.json` (ModelOpt `FP8_DEFAULT_CFG`, max calibration
over 512 COCO val2017 images; `calibrate_fp8_scales.py` regenerates it). Block
0 and blocks 27 to 31, the patch convolution, the norms, the GELU and the
attention matmuls stay fp16 or float32 as above. Quantized alone, each of those
six blocks moves the patch features 3.7% to 5.4%, every other block 0.7% to
2.6%. The default build stays unquantized.

TensorRT 11.5, batch 1, CUDA graph, 432 × 432; quality against the float32
PyTorch reference on 128 COCO val2017 images that calibration did not see:

| Build | B200 | B300 | Plan | Patch cosine, mean / min | Patch relative L2, mean / max |
|---|---|---|---|---|---|
| fp16 (default) | 2.39 ms | 2.72 ms | 1219 MiB | 0.99998 / 0.99993 | 0.4% to 0.7% / 1.2% |
| FP8 (this recipe) | 2.31 ms (1.04x) | 2.18 ms (1.25x) | 733 MiB | 0.9977 / 0.9964 | 6.7% / 8.5% |
| FP8, all 32 blocks (not used) | 2.32 ms (1.03x) | 2.07 ms (1.31x) | 622 MiB | 0.9914 / 0.9879 | 13.1% / 15.5% |

The pooled features follow the patch features (FP8: cosine 0.9981, relative
L2 6.1%). Leave-one-out 20-NN top-1 on 2,999 ImageNet validation images (the
first 60 classes): pooled features 87.16% (B200) and 87.10% (B300), patch-mean
features 67.96% and 67.86%, against 87.23% and 68.32% for the reference; 95% of
the 10 nearest neighbours of each image stay the same. No non-finite output.
The plan inspector shows 208 FP8 layers, and the FP8 GEMMs accumulate in
float32. A PyTorch simulation of the same quantization gives the same error,
so the loss comes from the 8-bit activations and weights, not from TensorRT.

The FP8 E2E case gates cosine >= 0.99 and relative L2 <= 0.15 on its image
(measured 0.996 to 0.997 and 7.6% to 9.0%); builds with every activation scale
multiplied by 0.1 or 0.3 fail it. NVFP4 was not built.
