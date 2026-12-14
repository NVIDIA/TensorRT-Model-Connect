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
