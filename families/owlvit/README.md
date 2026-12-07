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

## FP8 quantization

`--quantization fp8` quantizes the text tower only, the recipe OWLv2 ships:
q/k/v/`out_proj`, `fc1` and `fc2` of its 12 layers get per-tensor FP8 weights
(amax / 448, with a floor of 2^-24) and static activation scales from
`fp8_activation_scales.json` (ModelOpt `FP8_DEFAULT_CFG`, max calibration on
200 COCO validation images with the 80 class queries; text layer 0 `mlp.fc2`
stays fp16 as an outlier). The image tower, the heads, embeddings, layer
norms and attention matmuls stay fp16. The scale file holds the image tower
and the three 768-wide head projections too, but they are not enabled
(`quantization.DEFAULT_PARTS`).

Batch 1, TensorRT 11.4, both engines together (fp16 is the default build):

| GPU | fp16 ms | FP8 ms | FP8 vs fp16 | bundle MiB fp16 / FP8 |
|---|---|---|---|---|
| B200 | 0.941 | 0.915 | 1.03x | 306.1 / 273.2 |
| B300 | 0.893 | 0.865 | 1.03x | 306.4 / 272.7 |

COCO detection as above (B300): AP 35.27 and AP50 52.37 with FP8, against
35.10 / 52.18 for fp16 and 35.08 / 52.10 for PyTorch fp32; class-logit
correlation 0.9997. Parts measured on B300 against the plain fp16 engine
(0.840 ms):

| FP8 parts | AP / AP50 | logit correlation | ms | bundle MiB |
|---|---|---|---|---|
| text (shipped) | 35.25 / 52.30 | 0.9993 | 0.821 | 265.8 |
| image tower | 34.56 / 51.84 | 0.966 | - | 219.9 |
| heads | 34.89 / 52.26 | 0.9990 | - | 297.5 |
| text and image tower | 34.60 / 51.65 | 0.966 | 0.802 | 187.4 |
| text, image tower and heads | - | - | 0.788 | 185.4 |

FP8 on the image tower moves the class logits far from the reference
(correlation 0.966) for at most 1.07x; the heads give no size or speed.

### NVFP4

Not built: the text tower is launch bound at 16 tokens and the image tower
already fails the quality bar in FP8.
