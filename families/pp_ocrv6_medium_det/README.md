# PP-OCRv6 medium detection

This family builds the
[PaddlePaddle/PP-OCRv6_medium_det_safetensors](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors)
checkpoint as a single FP32 TensorRT engine. The `image_to_boxes` Task accepts one RGB
image and returns text-region axis-aligned boxes in original image pixels with
confidence scores and class ID 0. The detector locates text regions.

The native runtime uses OpenCV core and imgproc for contour extraction. The dynamic
image profile keeps the reference processor's aspect-ratio and size rules. The E2E
suite compares the native Task output with the PyTorch model and its official
image processor in an isolated reference environment.
