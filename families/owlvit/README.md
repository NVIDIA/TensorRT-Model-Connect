# OWL-ViT

The native `image_text_to_boxes` task accepts dotted text prompts, with one
text-engine inference per non-empty phrase. Each request supports at most
64 phrases and 65,536 bytes of prompt text in total. Duplicate phrases count
toward the phrase limit; empty dotted segments do not. The byte limit includes
separators and whitespace.

Source RGB images support at most 16,777,216 pixels, with neither side exceeding
8,192 pixels. For contiguous float32 RGB this bounds the caller image to
192 MiB and the source-sized RGB-byte scratch buffer to 48 MiB. Source dimensions
are checked before byte-count multiplication, pixel reads, or scratch allocation.
The same limits apply to the standalone native preprocessing entry point.

The runtime rejects requests over either limit before image preprocessing,
tokenization, or engine execution. Accepted phrases retain the existing
tokenization and truncation to the built text profile. These limits bound
preprocessing and phrase-dependent work for one request; callers remain
responsible for deployment-level scheduling and admission.

## Precision

Both engines build in fp16 by default; `--precision fp32` builds the previous
fp32 engines (TF32 off). fp16 matmuls and the patch convolution accumulate in
fp32 (operands cast to fp32 around the product, the same request OWLv2 makes):
it keeps the detection scores closer to the reference for about 6% of the
fp16 time. Batch 1, TensorRT 11.4, both engines together (768 x 768 input):

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | bundle MiB fp32 / fp16 |
|---|---|---|---|---|
| B200 | 5.420 | 0.941 | 5.8x | 586.3 / 306.1 |
| B300 | 5.189 | 0.893 | 5.8x | 586.3 / 306.4 |

COCO detection on 300 held-out validation images (2000 to 2299, the 80 class
names as `a photo of a <class>` queries, 100 best patches per image): AP
35.10 and AP50 52.18 for the fp16 engine against 35.08 and 52.10 for PyTorch
fp32 (B300); class-logit correlation with PyTorch 0.99990; no non-finite
output on noise, black and white images.
