# GLPN-KITTI spatial features

This family uses the trained GLPN encoder in
[vinvino02/glpn-kitti](https://huggingface.co/vinvino02/glpn-kitti) to run
`image_to_spatial_features` on TensorRT. It returns four CHW feature maps in
encoder order, at strides 4, 8, 16 and 32, with 64, 128, 320 and 512 channels.
The encoder runs in fp16 by default (`--precision fp32` keeps the FP32 encoder) on one
GPU and serves one RGB image per request. The input pixels and the four maps are FP32
in both precisions.

Build a bundle with the checkpoint and processed image size. Each axis defaults
to 224 and supports multiples of 32 from 32 through 1024. At runtime source
dimensions must round down to the chosen engine dimensions. The runtime downsamples
with a separable bilinear filter and reports the resulting source-to-processed
geometry. UInt8 inputs are scaled by 1/255. Float32 inputs use the SDK's normalized
RGB convention, with conversion to the 8-bit grid when a resize is needed.

The checkpoint's PyTorch state dictionary is loaded on the CPU with
`weights_only=True` using PyTorch 2.10 through 2.13 or 2.15 and newer. Encoder tensors are
validated against the expected topology. The decoder
parameters are unused. The offline E2E compares all four maps with the pinned
Transformers GLPN encoder and records the input, maps and channel previews; the FP32
and fp16 cases have their own error bounds.
See [asset licenses](../../ASSET_LICENSES.md) for the image fixture.

## Precision

fp16 is the default because it is 3.3x to 4.1x faster than FP32 with a small error.
In fp16 the query is scaled before the attention dot product, so the scores stay in
the fp16 range. TensorRT 11.5, batch 1; 200 held-out ADE20K
validation images resized to the engine size, maps compared with the Transformers
FP32 encoder (relative L2 per map, mean / worst image), and the depth that the
checkpoint's own decoder and head compute from the maps:

| Item | FP32 | fp16 (default) |
|---|---|---|
| 224x224 latency B200, eager / CUDA graph | 6.179 / 5.799 ms | 1.689 / 1.491 ms (3.7x / 3.9x) |
| 224x224 latency B300, eager / CUDA graph | 5.674 / 5.438 ms | 1.727 / 1.387 ms (3.3x / 3.9x) |
| 480x640 latency B200, eager / CUDA graph | 9.106 / 8.587 ms | 2.481 / 2.200 ms (3.7x / 3.9x) |
| 480x640 latency B300, eager / CUDA graph | 8.678 / 8.241 ms | 2.289 / 1.996 ms (3.8x / 4.1x) |
| Plan size (224x224) | 235.2 MiB | 119.6 MiB |
| Map relative L2, mean (stage 1 to 4) | 0.001% to 0.017% | 0.14% to 0.42% |
| Map relative L2, worst image | 0.021% | 0.93% |
| Depth mean absolute relative difference | 0.007% | 0.04% |
| Non-finite values | 0 | 0 |

The fp16 E2E case (`glpn-kitti-fp16-vehicle`) bounds each map at a largest absolute
error of 0.1 and a relative L2 of 0.01; measured at most 0.024 and 0.0033 on B200 and
B300. The FP32 case keeps the FP32 bounds, which also catch small reference defects
(for example a wrong layer-norm epsilon) that the fp16 bounds cannot see.
