# DepthPro

Build [Apple DepthPro-hf](https://huggingface.co/apple/DepthPro-hf) as a single-device
TensorRT bundle with `task=image_to_metric_geometry`, in fp16 (default) or fp32. DepthPro's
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

## Precision

`--precision fp16` (the default) runs the three DINOv2 towers, the fusion decoder and the
field-of-view head in fp16. Layer-norm statistics are computed in float32, and the engine
input and outputs stay float32. `--precision fp32` builds the float32 engine (TF32 off).

TensorRT 11.5, batch 1, 1536 × 1536 network input, engine GPU time per image (median of
30 runs):

| Precision | B200 | B300 | Plan |
|---|---|---|---|
| fp32 | 414.5 ms | 364.6 ms | 3683 MiB |
| fp16 (default) | 27.4 ms (15.1x) | 26.9 ms (13.5x) | 1851 MiB |

Against Transformers FP32 on 48 ImageNet validation images, the fp16 engine has a mean
absolute relative depth error of 0.34% (B300) and 0.38% (B200), 2.4% and 3.6% on the worst
image, and a focal length error of 0.12% to 0.14% (0.64% worst). Most of this error comes
from the fusion decoder and the depth head: building them in float32 lowers the worst image
to 1.3% but makes the engine 3.6x slower. A float32 field-of-view branch lowers the focal
length error to 0.03% at 1.3x the time; a float32 residual stream in the towers changes
nothing. No fp16 build gave a non-finite value.
