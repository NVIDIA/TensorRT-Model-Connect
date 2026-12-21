# PP-OCRv6 Tiny Det

This family builds the
[PaddlePaddle/PP-OCRv6_tiny_det_safetensors](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_safetensors)
checkpoint as one FP32 TensorRT engine. The `image_to_boxes` Task takes one RGB image
and returns axis-aligned text-region boxes in original-image coordinates, each with a
confidence and class ID 0.

The graph implements PP-LCNetV4, residual squeeze-and-excitation pyramid fusion, and
the detection head. The native runtime uses OpenCV core and imgproc for contour
extraction. The E2E tests compare the reported boxes with the published Transformers
model and image processor in an isolated reference environment. See [NOTICE](NOTICE)
for source attribution.

## Quantization

FP8 and NVFP4 are not used; the build accepts only FP32 and rejects
quantization. This was not measured on GPU for this family. The FP8 recipes in
this repository run on an fp16 graph, so an fp16 build would come first.

- The checkpoint has 0.44M weights (about 1.8 MB in fp32), so the engine is not
  bound by weight reads.
- One 736 x 736 image (the profile's optimum size) takes about 1.8 GMAC, one
  960 x 960 image about 3.0 GMAC. The layers are narrow: backbone channels are
  16 to 160 and the neck has 64 channels. 53% of the work is in 1 x 1
  convolutions (the widest are 32 to 64 channels at a quarter of the input
  resolution), 30% in 3 x 3 neck and head convolutions with 16 output
  channels, and 6% in depthwise convolutions. With so few channels on large
  feature maps, these layers are bound by reading and writing activations, not
  by the math that FP8 would speed up. This also holds at the 4000 x 4000
  profile limit (about 52 GMAC, the same narrow layers).
- NVFP4: TensorRT has no FP4 convolution, and the model has no linear layer.
