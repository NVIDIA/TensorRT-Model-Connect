# LightGlue with SuperPoint

The `lightglue` family implements the C/C++ SDK Task `images_to_keypoint_matches`
for [ETH-CVG/lightglue_superpoint](https://huggingface.co/ETH-CVG/lightglue_superpoint).
Use `trtmc::ImagesToKeypointMatches` with a pair of RGB images. The result owns
matched point pairs in the original image coordinates, per-image detector
indices, and confidence scores.

The family supports one FP32 pair per request on TensorRT. It resizes the
images independently to 480×640 and enforces a maximum of 2,048 detector
candidates per image. It returns an error if that maximum is exceeded.
Original images can differ in extent and may be up to 4,096 pixels per side.
Normalized Float32 RGB is converted to RGB bytes by truncating each channel
after multiplication by 255, before the same Pillow-style resize as UInt8.

The upstream model card documents the checkpoint's noncommercial research
terms. The checkpoint weights are distributed by the upstream model authors.
