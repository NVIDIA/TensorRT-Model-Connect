# EfficientLoFTR

This family matches keypoints in a pair of 480 × 640 grayscale RGB images.
It builds a single FP32 TensorRT plan from the pinned EfficientLoFTR
checkpoint. The C++ Task returns the postprocessed pixel coordinates and
matching scores. The caller supplies each image at the processor geometry.

The E2E uses two views of the Middlebury Stereo 2006 Aloe scene. See
[ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the source and attribution.
