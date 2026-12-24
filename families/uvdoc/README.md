# UVDoc document rectification

Implements `PaddlePaddle/UVDoc_safetensors` at revision
`bfa6aad03b549c7e2cf89cefd2fb02ba3bef2ae4` using one FP32 TensorRT mesh predictor.
The family owns RGB rescaling, BGR predictor input, aligned-corner bilinear
resizing, learned mesh interpolation and zero-padded bilinear image sampling.

Use `images_text_to_image_edit` with one document image, empty text and no
initial latents. Outputs are RGB `[0,1]` at the original image dimensions.
The learned predictor always consumes 712x488 pixels; input image dimensions
may differ. UInt8 RGB and finite Float32 `[0,1]` RGB are accepted.
Text instructions, multiple images, unsupported precision and distributed builds
are rejected.

Two family E2E cases compare portrait and landscape rectification through the
public SDK with the complete Transformers 5.20.2 reference, including its final
pixel conversion. Native geometry tests cover identity, center and out-of-image
meshes, predictor channel order and aligned-corner resizing.

## FP8 quantization study (not shipped)

The mesh predictor stays fp32 (TF32 off): FP8 and a 16-bit default were measured
and neither is used. Measured with TensorRT 11.5 at batch 1; quality is against
PyTorch fp32 on 136 held-out receipt, form and invoice pages (rectified image
mean absolute error in `[0,1]`, the E2E bound is 0.003; mesh error in the
`[-1,1]` grid units).

| Build | Engine ms B200 / B300 | Request ms 650x420 page B200 / B300 | Bundle MiB | Image MAE mean / worst page | Mesh error worst |
|---|---|---|---|---|---|
| fp32 (default) | 2.24 / 2.16 | 20.2 / 32.9 | 30.4 | 0.00007 / 0.0002 | 0.0001 |
| fp16 | 0.29 / 0.28 | 18.4 / 31.2 | 16.6 | 0.0047 to 0.0060 / 0.018 | 0.0067 |
| fp16, head fp32 | 0.39 / 0.38 | 18.4 / 31.2 | 17.1 | 0.0030 / 0.011 | 0.0068 |
| FP8 + fp16 | 0.33 / 0.34 | 18.5 / 31.2 | 9.9 | 0.019 / 0.073 | 0.019 |

FP8 recipe: the 41 dense backbone convolutions (5x5, dilated, 32 to 128
channels) with one weight scale per output channel and a static input scale
(max over 306 document pages); the first convolution (3 input channels) and the
head stay fp16. The plan runs e4m3 implicit-GEMM convolution kernels.

Why not shipped:

- A request is bound by the CPU: resize to 712x488 and rectification at the
  original size take about 18 ms (B200) for a 650x420 page and about 0.5 s for a
  3508x2481 page, while the engine takes 2.2 ms in fp32. Any engine change gives
  at most 1.05x to 1.10x per request.
- FP8 output differs too much: the rectified image error is 270 times the fp32
  error and 6 times the E2E bound. fp16 alone already exceeds the E2E bound on
  average (the TensorRT fp16 mesh error is 0.0067, PyTorch fp16 gives 0.0012
  on the same pages), so a 16-bit default is not
  clearly safe either.
- NVFP4 does not apply: TensorRT has no FP4 convolution.

Revisit if the CPU rectification moves to the GPU; then a TF32 engine (0.40 to
0.42 ms, image MAE 0.0010) is the first candidate, before fp16 or FP8.
