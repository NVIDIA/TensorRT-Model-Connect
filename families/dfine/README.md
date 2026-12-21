# D-FINE Objects365

This family owns `ustc-community/dfine-xlarge-obj365` revision
`a99923ec2727499f769a82edba864299fceaca48`, with batch one, FP32 and the
published 640×640 image profile. Its TensorRT graph includes HGNetV2, the
hybrid encoder, proposal selection, multiscale deformable attention and all
six decoder layers with distribution refinement and location quality scores.
TensorRT grid sampling implements deformable attention without custom GPU
kernels. The public `image_to_boxes` v1.0 Task and `trtmc detect` return original
image pixel boxes, Objects365 class IDs and confidence scores.

Preprocessing matches the published Pillow bilinear RGB resize and rescaling;
the checkpoint does not normalize or pad images. Public input is HWC RGB
float pixels in [0,1], quantized to bytes before the published image resize.
Postprocessing retains the top 300 query/class scores above 0.5, using focal
sigmoid scores. It applies no nonmaximum suppression or box clipping.
Repeated and rejected requests retain no image-specific state. The Task has no
runtime configuration fields. Rebuild older `object_detection` bundles for the
new primary Task. The raw engine outputs remain `logits` and `pred_boxes`.

```bash
trtmc build /path/to/dfine-xlarge-obj365 -o detector.bundle \
  --family dfine --task image_to_boxes --precision fp32
trtmc detect detector.bundle --runtime-root /path/to/runtime --image image.jpg
```

Tests use the unmodified Transformers 5.3.0 FP32 eager reference. Small
rectangular models check backbone features, encoder features, proposals,
decoder states and final logits/boxes. The real checkpoint checks raw engine
outputs and all native detections for multiple source geometries, mirrored
images, repeat/rejection recovery and CLI execution. The detector image
fixture is a family-owned copy of the repository's existing detector fixture.
All tolerances are fixed in the family manifest.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/dfine/tests --e2e-model dfine -q
```
