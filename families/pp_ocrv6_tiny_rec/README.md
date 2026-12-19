# PP-OCRv6 tiny text recognition

This family implements `images_text_to_text` for the
[PaddlePaddle PP-OCRv6 tiny recognition checkpoint](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_safetensors).
Pass one contiguous RGB crop of a text line in a user message with an empty
prompt. The native runtime accepts uint8 RGB or float32 RGB in [0, 1]. It
returns the recognized UTF-8 text and CTC character ids after removing blanks
and collapsing repeats. The FP32 TensorRT engine supports dynamic widths after
resizing to height 48 and padding short lines. Build and runtime use one GPU.

The premerge cases check the native text and token ids against the published
Transformers model and processor. Each case renders its own input image for
the test and records that file in the evidence report.

## Quantization

FP8 and NVFP4 are not used; the build accepts only FP32 and rejects
quantization. This was not measured on GPU for this family. The FP8 recipes in
this repository run on an fp16 graph, so an fp16 build would come first.

- The checkpoint has 1.1M weights (about 4.5 MB in fp32), so the engine is not
  bound by weight reads.
- One text line of 48 x 640 (the profile's optimum width) takes about
  0.37 GMAC, about 1.8 GMAC at the 3200-pixel width limit. 79% of it is in
  1 x 1 convolutions of at most 320 channels on feature maps of 3 to 12 rows,
  12% in the CTC head (80 to 6906 classes). These GEMMs are too small for FP8
  to shorten the engine time, which is set by the number of layers and kernel
  launches.
- NVFP4: TensorRT has no FP4 convolution, which covers most of the compute; the
  CTC head alone is too small to gain from FP4 weights.
