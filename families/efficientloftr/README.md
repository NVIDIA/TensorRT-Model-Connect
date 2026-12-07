# EfficientLoFTR

This family matches keypoints in a pair of 480 × 640 grayscale RGB images.
It builds a single FP32 TensorRT plan from the pinned EfficientLoFTR
checkpoint. The C++ Task returns the postprocessed pixel coordinates and
matching scores. The caller supplies each image at the processor geometry.

The E2E uses a pair of recorded camera observations from the repository's
GR00T N1.7 fixture. The two input files are byte-identical copies of the
episode 1262 frame 40 and episode 1267 frame 80 RGB images described in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md).
