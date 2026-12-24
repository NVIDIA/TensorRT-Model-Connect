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

## FP8

`--quantization fp8` (with the fp16 default precision) puts FP8 on 80 dense convolutions:
the engine is 44% smaller at the same speed, and every reference box is still found. The
default build stays unquantized. No FP8 or NVFP4 checkpoint of this model exists on the
Hub (searched 2026-12-21) and there is no official quantization config, so the weights are
quantized at build time. NVFP4 is not offered: TensorRT has no FP4 convolution.

Recipe: one-group convolutions with 16n input and output channels (90 candidates) get FP8
weights with a per-output-channel scale `amax / 448` and a static per-tensor input scale,
followed by an fp16 Dequantize. The input scales are max calibration (`amax / 448`) over
64 synthetic pages from `calibrate_fp8_scales.py`, stored in `fp8_activation_scales.json`
under a fingerprint of the checkpoint weights; a checkpoint without an entry raises. The
10 convolutions of the last intraclass block see inputs near zero (scale below the
smallest normal fp16 value) and stay fp16. The first stem convolution, the depthwise and
squeeze-excitation convolutions, the token convolutions and the two upsampling head layers
stay fp16.

TensorRT 11.5, optimization level 1; 96 synthetic pages (1043 reference boxes) that were
not used for calibration; same measurement as above, fp16 and FP8 engines built in the
same job:

| Item | fp16 (default) | FP8 |
|---|---|---|
| B200 736x736: engine eager / CUDA graph / request | 1.17 / 1.09 / 1.34 ms | 1.17 / 1.07 / 1.34 ms (1.00x) |
| B200 960x960: engine eager / CUDA graph / request | 1.68 / 1.56 / 1.96 ms | 1.69 / 1.56 / 1.97 ms (0.99x) |
| B300 736x736: engine eager / CUDA graph / request | 1.14 / 1.05 / 1.30 ms | 1.12 / 1.03 / 1.29 ms (1.01x) |
| B300 960x960: engine eager / CUDA graph / request | 1.62 / 1.52 / 1.90 ms | 1.64 / 1.51 / 1.91 ms (0.99x) |
| Plan size | 43.7 MiB | 24.5 MiB |
| FP8 layers in the engine | 0 | 85 |
| Reference boxes found (IoU >= 0.5) / extra boxes | 1043 of 1043 / 0 | 1043 of 1043 / 0 |
| Mean IoU of the found boxes | 0.999 | 0.982 |
| Probability-map pixel IoU at 0.3: mean / worst page | 0.9996 / 0.998 | 0.985 / 0.958 |
| Largest probability error | 0.06 to 0.11 | 0.85 to 0.88 |
| Non-finite probabilities | 0 | 0 |

The largest single-pixel probability error is large, but boxes come from the map
thresholded at 0.3, whose pixel IoU stays at or above 0.958 on every page. Simulating the
same FP8 rounding in PyTorch gives the same loss, so it comes from FP8 itself and not from
TensorRT.

The FP8 E2E cases (`pp-ocrv6-medium-det-fp8`) need an equal box count, box IoU at least
0.90 and score error at most 0.04 (measured: IoU at least 0.957, score error at most
0.027). Builds with the input scales multiplied by 0.1 find no box, and by 0.3 give
score errors of 0.044 to 0.11 and boxes that no longer match; both fail all three cases.
