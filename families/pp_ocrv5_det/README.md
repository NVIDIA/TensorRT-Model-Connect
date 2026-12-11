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
