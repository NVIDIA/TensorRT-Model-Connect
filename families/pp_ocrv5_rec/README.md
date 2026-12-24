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
