# PaddleOCRv6 recognition

Implements `PaddlePaddle/PP-OCRv6_medium_rec_safetensors` at revision
`024cad6a831de75c2c3c26e711ba8c4a82ccd24b`. The checkpoint declares
`pp_ocrv6_small_rec`; its LCNet-v4 backbone and recognition head are built
as one FP32 TensorRT engine. The family owns aspect-preserving bilinear resize,
RGB-to-BGR conversion, normalization, right padding and greedy CTC decoding.

Use the `images_text_to_text` Task with one user image and empty text. Results
contain recognized text and the collapsed nonblank character IDs from the
checkpoint vocabulary. Prompts, history, tools and multiple images are rejected.
RGB UInt8 or Float32 `[0,1]` inputs are accepted. The 48x320 profile accepts
images whose width/height ratio is at most 320/48; wider images are rejected.
Input preprocessing does not crop or stretch the text into that profile.

The manifest checks two generated text-line fixtures through the public SDK
against Transformers 5.20.2, requiring exact recognized text and character IDs.
Native tests cover BGR normalization, right padding, float validation and CTC
blank/duplicate handling, including repeated and Unicode characters.

## Quantization

FP8 and NVFP4 are not used; the build accepts only FP32 and rejects
quantization. This was not measured on GPU for this family. The FP8 recipes in
this repository run on an fp16 graph, so an fp16 build would come first.

- The checkpoint has 19.2M weights (about 77 MB in fp32, about 10 microseconds
  to read at about 8 TB/s), so the engine is not bound by weight reads.
- One 48 x 320 text line takes about 5.7 GMAC. 94% of it (5.3 GMAC) is in the
  1 x 1 convolutions of the PP-LCNetV4 backbone (256 to 1536 channels), but
  they run on small feature maps of 3 x 80 to 12 x 80 positions: as GEMMs they
  have only 240 to 960 rows, for example 480 x 512 x 1024. The CTC head
  (192 to 18710 classes over 40 time steps) adds 0.14 GMAC. At this size the
  engine time is set by the number of layers and kernel launches, not by the
  math that FP8 would speed up.
- NVFP4: TensorRT has no FP4 convolution, which covers almost all of the
  compute; the only large linear layer is the CTC head.
