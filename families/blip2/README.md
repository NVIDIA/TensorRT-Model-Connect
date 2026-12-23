# BLIP-2

The native image processor resizes the complete RGB image directly to the
checkpoint's square input. It preserves Pillow's bicubic coefficient and byte
rounding rules. Resize workspace uses one source row, four filtered rows,
axis coefficient tables and the fixed output; it does not allocate a
source-height by output-width intermediate image. This keeps tall, narrow
images from multiplying worker memory by the output width.

Applications accepting untrusted images should enforce source pixel and prompt
byte admission limits before calling the task. Input processing still takes
work proportional to the admitted input; the fixed inference profile and
generation limit do not replace application admission controls.

Reference preprocessing requires Pillow 13.x. Native resizing follows its
shape-dependent pass order, including vertical-first filtering for strongly
anisotropic downsampling, with byte rounding between passes. The native tests
include independent Pillow 13 pixel goldens and a tall-image allocation bound.

## Precision

The vision and decoder engines build in fp16 by default; `--precision fp32`
builds the previous fp32 engines (TF32 off). In fp16 the weights and the
activations between layers are fp16, the layer norms take their statistics in
fp32, the attention scores, mask and softmax stay fp32, and the engine inputs
and outputs (pixels, image features, logits) stay fp32.

One image and question, 16 generated tokens, 128-row sequence profile,
TensorRT 11.5 (engines driven like the native runtime, medians of 7 rounds):

| GPU | Request fp32 / fp16 | Decode step fp32 / fp16 | Vision fp32 / fp16 | Plans fp32 / fp16 |
|---|---|---|---|---|
| B200 | 301.8 / 36.8 ms (8.2x) | 17.62 / 2.06 ms | 18.47 / 2.47 ms | 13.9 / 7.0 GiB |
| B300 | 279.0 / 37.3 ms (7.5x) | 16.26 / 2.07 ms | 17.59 / 2.83 ms | 13.9 / 7.2 GiB |

Against the FP32 Transformers model on 64 held-out COCO validation images with
eight prompt styles (1160 teacher-forced positions over the prompt and the
greedy answer), the fp16 engines have a mean KL divergence of 0.00007 (B200)
and 0.00008 (B300) and 99.7% top-1 agreement, and give the same greedy answer (up to 24 tokens) for all 64
images. No non-finite logit occurred there or for noise, black and white images
decoded until the 128-row profile was full.
