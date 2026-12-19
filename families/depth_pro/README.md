# DepthPro

Build [Apple DepthPro-hf](https://huggingface.co/apple/DepthPro-hf) as a single-device
TensorRT bundle with `precision=fp32` and `task=image_to_metric_geometry`. DepthPro's
DINOv2 towers, patch pyramid, fusion decoder and field-of-view head execute in TensorRT.

The task accepts contiguous UInt8 or Float32 RGB images with up to 16,777,216 pixels.
Float32 RGB values are in [0,1]. The runtime resizes the normalized image to 1536 × 1536,
calibrates inverse depth using the predicted horizontal field of view, and returns depth
and 3D points in metres on the original image grid. The projection assumes square pixels,
a centered principal point and a pinhole camera. Axes are x right, y down and z forward.

The checkpoint is obtained separately under its publisher's terms. Graph topology and
test oracle follow Transformers 5.2.0 (Apache-2.0); see the
[DepthPro reference](https://github.com/huggingface/transformers/tree/v5.2.0/src/transformers/models/depth_pro).
Fixture provenance is listed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
