# PP-OCRv5 server detection

This family builds the
[PaddlePaddle/PP-OCRv5_server_det_safetensors](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det_safetensors)
checkpoint as a single TensorRT engine, in fp16 by default (`--precision fp32` keeps
the FP32 engine; input pixels and the output probability map are FP32 in both). The
`image_to_boxes` Task accepts one RGB image and returns text-region axis-aligned boxes
in original image pixels with confidence scores and class ID 0. The detector locates
text regions.

The native runtime uses OpenCV core and imgproc for contour extraction. The dynamic
image profile keeps the reference processor's aspect-ratio and size rules. The E2E
suite compares the native Task output with the PyTorch model and its official
image processor in an isolated reference environment.

## Precision

fp16 is the default: about 8x faster than FP32 with nearly the same boxes. The neck
has no normalization before the first head batch norm and its activations reach about
1.7e6 on ordinary pages, far above the fp16 range, so a plain fp16 engine returns NaN.
The family runs the neck scaled by 2^-8 (`weights.rescale_neck`): the neck input
convolution weights, the neck biases and batch-norm shifts are scaled and the first
head batch norm undoes the scale. Every neck operation is a convolution, an addition,
a nearest resize, a concatenation or a ReLU, so the result is the same, and powers of
two are exact in FP32.

TensorRT 11.5, optimization level 1 (unchanged); 64 held-out synthetic pages (640 to
1400 pixels wide, 1 to 8 words per line in DejaVu, Lato and Liberation fonts, 1,537
reference boxes), compared with the Transformers 5.20.2 FP32 model and its image
processor:

| Item | FP32 | fp16 (default) |
|---|---|---|
| Latency B200 960x960, eager / CUDA graph | 17.702 / 17.591 ms | 2.223 / 2.173 ms |
| Latency B300 960x960, eager / CUDA graph | 15.753 / 15.655 ms | 2.008 / 1.947 ms |
| Latency B200 704x960 / 544x960, CUDA graph | 14.02 / 11.35 ms | 1.78 / 1.46 ms |
| Latency B300 704x960 / 544x960, CUDA graph | 12.47 / 10.16 ms | 1.62 / 1.33 ms |
| Plan size | 86.0 to 86.3 MiB | 43.2 MiB |
| Reference boxes found (IoU >= 0.5) / extra boxes | 1,537 of 1,537 / 0 | 1,532 to 1,533 of 1,537 / 1 to 4 |
| Mean IoU of the found boxes | 1.000 | 0.998 |
| Probability-map pixel IoU at 0.3 | 1.0000 | 0.9992 to 0.9993 |
| Largest probability error | 5e-4 to 6e-4 | 0.38 to 0.45 |
| Non-finite probabilities | 0 | 0 |

The fp16 E2E cases (`pp-ocrv5-server-det-fp16`) use the FP32 bounds (equal box count,
box IoU at least 0.95, score error at most 0.015).

## FP8 study (not shipped)

FP8 is not used: quantizing the whole detector loses boxes and is slower than the fp16
default; quantizing only the neck keeps the boxes but gives no speed. No FP8 or NVFP4
checkpoint of this model exists on the Hub (only ONNX exports, searched 2026-12-21),
and there is no official quantization config. NVFP4 does not apply: the detector is
convolutions only, and TensorRT has no FP4 convolution.

Recipe tried (the CNN row of the team guidelines): one-group convolutions with 16n
input and output channels, FP8 weights with a per-output-channel scale `amax / 448`,
a static per-tensor input scale from max calibration over 32 other synthetic pages
(scaled with the neck), fp16 Dequantize. Grouped and depthwise convolutions, the first
stem convolution, the 65-channel refinement convolution, the 1-channel output
convolution and the transposed convolutions stay fp16. TensorRT 11.5, optimization
level 1, the same 64 pages as above:

| Item | fp16 (default) | FP8 all (112 convolutions) | FP8 backbone | FP8 neck and head |
|---|---|---|---|---|
| Latency B200 960x960, eager / CUDA graph | 2.223 / 2.173 ms | 2.430 / 2.348 ms | 2.456 / 2.380 ms | 2.231 / 2.163 ms |
| Speed vs fp16, B200 | 1.00x | 0.91x / 0.93x | 0.91x / 0.91x | 1.00x / 1.00x |
| Latency B300 960x960, eager / CUDA graph | 2.008 / 1.947 ms | 2.175 / 2.074 ms | 2.173 / 2.086 ms | 2.000 / 1.926 ms |
| Speed vs fp16, B300 | 1.00x | 0.92x / 0.94x | 0.92x / 0.93x | 0.98x / 0.99x |
| Plan size | 43.2 MiB | 24.2 to 24.3 MiB | 32.0 MiB | 35.8 MiB |
| Reference boxes found / extra boxes | 1,532 to 1,533 / 1 to 4 | 1,460 to 1,467 / 229 to 235 | 1,465 to 1,466 / 237 to 238 | 1,520 to 1,523 / 11 to 12 |
| Probability-map pixel IoU at 0.3 | 0.9992 to 0.9993 | 0.960 | 0.961 | 0.994 |

Speed ratios are against the fp16 engine of the same run.

The same layers quantized in PyTorch (no TensorRT) give 1,466 / 224 (all), 1,465 / 231
(backbone) and 1,525 / 9 (neck and head), so the loss comes from FP8 itself; the
backbone is the sensitive part. The neck-only build keeps the speed and is 17% smaller,
but changes about 3.5 times as many boxes as fp16 (25 to 29 against 7 to 8 of 1,537);
that was not judged worth a quantized build path.
