# GLPN-KITTI spatial features

This family uses the trained GLPN encoder in
[vinvino02/glpn-kitti](https://huggingface.co/vinvino02/glpn-kitti) to run
`image_to_spatial_features` on TensorRT. It returns four CHW feature maps in
encoder order, at strides 4, 8, 16 and 32, with 64, 128, 320 and 512 channels.
The encoder runs in FP32 on one GPU and serves one RGB image per request.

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
Transformers GLPN encoder and records the input, maps and channel previews.
See [asset licenses](../../ASSET_LICENSES.md) for the image fixture.
