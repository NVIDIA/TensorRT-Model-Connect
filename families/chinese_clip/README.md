# Chinese-CLIP

The family owns OFA-Sys Chinese-CLIP image/text embedding, including the BERT
text tower, vision transformer, WordPiece tokenizer, and Pillow-compatible
bicubic image preprocessing. The pinned checkpoint's processor resizes directly
to its configured square dimensions without a center crop.

## Precision

Both engines build in fp16 by default; `--precision fp32` builds the previous
fp32 engines (TF32 off). In fp16 the layer norms take their statistics in fp32,
the padding mask uses a finite penalty and the embeddings leave the engines in
fp32. Batch 1, TensorRT 11.4, both engines together:

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | bundle MiB fp32 / fp16 |
|---|---|---|---|---|
| B200 | 3.236 | 0.698 | 4.6x | 718.8 / 361.7 |
| B300 | 3.113 | 0.701 | 4.4x | 718.8 / 363.0 |

ImageNet zero-shot (1000 held-out validation images, one per class, Chinese
class names from the CLIP_benchmark project, prompt `{}的照片。`): top-1 44.5%
for PyTorch fp32, the fp32 engine and the fp16 engine; the fp16 engine picks
the PyTorch class on 99.7% to 99.8% of the images; no non-finite output on
noise, black and white images and on 64-token prompts.

Native preprocessing uses address-sized buffer offsets and clamps resampling
support before converting coordinates to integer indices. Callers must provide
the full source image storage described by the SDK request.

Resize workspace uses one source row, four filtered rows, axis coefficient
tables and the fixed output. It no longer allocates a full source byte image or
a `source_height * output_width * 3` intermediate. Horizontal byte rounding and
bicubic coefficients are unchanged.

Applications accepting untrusted inputs should enforce raw text byte and source
image pixel admission limits before calling either task. Tokenization and
resizing still take work proportional to the admitted input. The encoded-token
profile limit is checked after tokenization and is not a raw input budget.

Reference preprocessing requires Pillow 13.x. Native resizing follows its
shape-dependent pass order, including vertical-first filtering for strongly
anisotropic downsampling, with byte rounding between passes. The native tests
include independent Pillow 13 pixel goldens and a tall-image allocation bound.
