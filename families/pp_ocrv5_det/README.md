# PP-OCRv5 mobile text segmentation

Builds `PaddlePaddle/PP-OCRv5_mobile_det_safetensors` at revision
`c5041d225cf951ff06900ab81a3c7d543c45e2ad` as one FP32 TensorRT engine.
The `image_to_semantic_segmentation` Task exposes the model's dense text
probabilities and thresholded text/background labels. Class 0 is background;
class 1 is text. Scores are `[class,height,width]` probabilities `[1-p,p]`.
`mask_threshold` defaults to 0.3 and must be finite and strictly between 0 and 1.

This initial profile requires a 960x960 RGB image, UInt8 or Float32 `[0,1]`.
That geometry passes unchanged through the checkpoint's published resize rule.
The family implements its normalization and channel permutation, then returns
labels in the original image grid. Other image shapes are rejected.
This Task exposes dense segmentation; it does not extract text boxes or perform
recognition. No contour or polygon postprocessing is implied.

The family manifest compares every probability against Transformers 5.20.2 at
0.0005 absolute error and text-mask IoU of at least 0.999 through the public SDK,
using two generated text images and two thresholds. Native CPU checks cover
normalization, channel permutation, equivalent byte/float inputs and rejection
of invalid image dimensions and nonfinite pixels.

## Quantization

FP8 and NVFP4 are not used; the build accepts only FP32 and rejects
quantization. This was not measured on GPU for this family. The FP8 recipes in
this repository run on an fp16 graph, so an fp16 build would come first.

- The checkpoint has 3.55M weights (about 14 MB in fp32, about 2 microseconds
  to read at about 8 TB/s), so the engine is not bound by weight reads.
- One 960 x 960 image takes about 4.9 GMAC, spread over narrow layers: the
  PP-LCNetV3 (scale 0.75) backbone about 1.9 GMAC (1.6 GMAC in 1 x 1 pointwise
  convolutions of at most 384 channels, 0.2 GMAC depthwise), the four 3 x 3
  neck convolutions from 96 to 24 channels about 1.6 GMAC, and the 3 x 3 head
  convolution from 96 to 24 channels at 240 x 240 about 1.2 GMAC. With 24
  output channels and large feature maps, these layers are bound by reading and
  writing activations, not by the math that FP8 would speed up.
- NVFP4: TensorRT has no FP4 convolution, and the model has no linear layer.
