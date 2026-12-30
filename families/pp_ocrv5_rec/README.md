# PaddleOCRv5 server recognition

Implements `PaddlePaddle/PP-OCRv5_server_rec_safetensors` at revision
`542979d7cc3791732bb12af35313a6840952d79f`. The checkpoint declares
`pp_ocrv5_server_rec`; its HGNet-v2 backbone and recognition head are built
as one TensorRT engine, in fp16 by default (`--precision fp32` keeps the FP32
engine). The engine input pixels and output probabilities are FP32 in both
precisions. The family owns aspect-preserving antialiased bilinear resize,
RGB channel preservation, normalization, right padding and greedy CTC decoding.

Use the `images_text_to_text` Task with one user image and empty text. Results
contain recognized text and the collapsed nonblank character IDs from the
checkpoint vocabulary. Prompts, history, tools and multiple images are rejected.
RGB UInt8 or Float32 `[0,1]` inputs are accepted. The 48x320 profile accepts
images whose width/height ratio is at most 320/48; wider images are rejected.
Input preprocessing does not crop or stretch the text into that profile.

The manifest checks two generated text-line fixtures through the public SDK
against Transformers 5.20.2, requiring exact recognized text and character IDs.
Native tests cover RGB normalization, right padding, float validation and CTC
blank/duplicate handling, including repeated and Unicode characters.

## Precision

fp16 is the default: 3.8x to 5.5x faster than FP32 with the same recognized text.
TensorRT 11.5, one 48x320 crop; 256 held-out synthetic text lines (1 to 4 rendered
words or numbers in DejaVu, Lato and Liberation fonts, some blur, noise, inversion
and rotation), compared with the Transformers 5.20.2 FP32 model:

| Item | FP32 | fp16 (default) |
|---|---|---|
| Latency B200, eager / CUDA graph | 2.353 / 2.291 ms | 0.479 / 0.430 ms |
| Latency B300, eager / CUDA graph | 2.241 / 2.177 ms | 0.593 / 0.394 ms |
| Plan size | 81.4 MiB | 41.4 to 41.5 MiB |
| Character IDs equal to Transformers | 256 / 256 | 256 / 256 |
| Text equal to the rendered string | 94.9% | 94.9% |
| Largest probability error | 3e-4 | 0.33 to 0.59 |
| Non-finite probabilities | 0 | 0 |

The largest fp16 probability error does not change the greedy CTC result on any line. The fp16 E2E cases (`pp-ocrv5-server-rec-fp16`)
require the same exact text and character IDs as the FP32 cases.

## FP8 study (not shipped)

FP8 is not used: in this recognizer it reads text much worse and is not faster than
the fp16 default. No FP8 or NVFP4 checkpoint of this model exists on the Hub (only
ONNX exports and an INT8 build for another runtime, searched 2026-12-21), and there is
no official quantization config. NVFP4 does not apply: 98% of the 5.9 GMAC per crop
is in convolutions, and TensorRT has no FP4 convolution.

Recipe tried (the CNN row of the team guidelines): every one-group convolution with 16n
input and output channels (54 of 86 convolutions; the stem, the depthwise and the odd
convolutions stay fp16), FP8 weights with a per-output-channel scale `amax / 448`, a
static per-tensor input scale from max calibration over 64 other synthetic lines, fp16
Dequantize. A second build also quantized the linear layers of the SVTR neck and the
CTC head. TensorRT 11.5, one 48x320 crop, the same 256 lines as above:

| Item | fp16 (default) | FP8 convolutions | FP8 convolutions and linears |
|---|---|---|---|
| Latency B200, eager / CUDA graph | 0.479 / 0.430 ms | 0.555 / 0.466 ms (0.86x / 0.92x) | 0.575 / 0.466 ms (0.83x / 0.92x) |
| Latency B300, eager / CUDA graph | 0.593 / 0.394 ms | 0.820 / 0.430 ms (0.72x / 0.92x) | 0.877 / 0.434 ms (0.68x / 0.91x) |
| Plan size | 41.4 to 41.5 MiB | 25.2 to 25.4 MiB | 23.5 MiB |
| Character IDs equal to Transformers FP32 | 256 / 256 | 140 to 144 / 256 | 142 / 256 |
| Text equal to the rendered string | 94.9% | 55.5% to 57.4% | 56.3% to 56.6% |

Plan inspector: 78 and 90 layers read FP8 tensors. The same layers quantized in
PyTorch (FP8 rounding of weights and inputs, no TensorRT) also match only 56% of the
lines, so the loss comes from FP8 itself, not from TensorRT. At batch 1 the
convolutions are small (6 x 80 and 3 x 80 positions in the last stages), so FP8 does
not save time.
