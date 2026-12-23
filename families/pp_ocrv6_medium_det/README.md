# PP-OCRv6 medium detection

This family builds the
[PaddlePaddle/PP-OCRv6_medium_det_safetensors](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors)
checkpoint as a single TensorRT engine, in fp16 by default (`--precision fp32` keeps the
FP32 engine; input pixels and the output probability map are FP32 in both). The
`image_to_boxes` Task accepts one RGB image and returns text-region axis-aligned boxes in
original image pixels with confidence scores and class ID 0. The detector locates text
regions.

The native runtime uses OpenCV core and imgproc for contour extraction. The dynamic
image profile keeps the reference processor's aspect-ratio and size rules. The E2E
suite compares the native Task output with the PyTorch model and its official
image processor in an isolated reference environment.

## Precision

fp16 is the default: about 7x faster than FP32 per request with the same boxes. The
largest activation on ordinary pages is about 840 (a neck convolution), far inside the
fp16 range, so the graph needs no rescaling; batch norms are folded in FP32 and then cast.

TensorRT 11.5, optimization level 1 (unchanged); 64 synthetic pages (736 to 2560 pixels
on a side after resizing, 1 to 8 words per line in DejaVu, Lato and Liberation fonts,
692 reference boxes), compared with the Transformers 5.20.0 FP32 model and its image
processor. Request time is the wall time of one synchronous call: pixels to the GPU, the
engine, the probability map back to the host.

| Item | FP32 | fp16 (default) |
|---|---|---|
| B200 736x736: engine eager / CUDA graph / request | 9.25 / 9.11 / 9.42 ms | 1.18 / 1.09 / 1.36 ms |
| B200 960x960: engine eager / CUDA graph / request | 14.18 / 14.03 / 14.46 ms | 1.68 / 1.57 / 1.96 ms |
| B300 736x736: engine eager / CUDA graph / request | 8.92 / 8.79 / 9.08 ms | 1.14 / 1.04 / 1.30 ms |
| B300 960x960: engine eager / CUDA graph / request | 13.97 / 13.84 / 14.24 ms | 1.64 / 1.52 / 1.91 ms |
| Plan size | 86.0 to 86.3 MiB | 43.7 to 43.8 MiB |
| Reference boxes found (IoU >= 0.5) / extra boxes | 692 of 692 / 0 | 692 of 692 / 0 |
| Mean IoU of the found boxes | 1.000 | 0.999 |
| Probability-map pixel IoU at 0.3 | 1.0000 | 0.9996 |
| Largest probability error | 2e-4 | 0.07 to 0.08 |
| Non-finite probabilities | 0 | 0 |

The fp16 E2E cases (`pp-ocrv6-medium-det-fp16`) use the FP32 bounds (equal box count,
box IoU at least 0.95, score error at most 0.015).
