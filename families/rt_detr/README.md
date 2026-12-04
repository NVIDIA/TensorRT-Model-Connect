# RT-DETR

This family builds RT-DETR detectors (`PekingU/rtdetr_r101vd_coco_o365` in the
manifest) for `object_detection` as one TensorRT engine: square input (640 x 640
by default, a multiple of 32), batch 1, fp32 or fp16 (the manifest uses fp32).
The engine holds the ResNet-D backbone, the hybrid encoder (one transformer
layer on the stride-32 level, then the convolutional fusion of the three
levels) and the decoder (query selection, 6 layers with self-attention and
deformable cross-attention, 300 queries, class and box heads). The runtime
keeps detections with a score of at least 0.3.

## Build and run

```bash
python -m pip install -r families/rt_detr/requirements.txt
export PYTHONPATH=core/builder:apps/benchmark:.
python -m tensorrt_model_connect build PekingU/rtdetr_r101vd_coco_o365 \
  --revision ff44b69152a72cc752677665fb4539507d56a99d \
  --precision fp32 --image-height 640 --image-width 640 \
  --output rtdetr-r101vd-coco-o365.bundle
cmake -S . -B build -DTRTMC_BUILD_TESTS=ON
cmake --build build --parallel 8 --target \
  trtmc trtmc_backend_trt trtmc_model_rt_detr test_rt_detr_preprocess_and_decode
build/trtmc detect rtdetr-r101vd-coco-o365.bundle --runtime-root "$PWD/build" \
  --image families/rt_detr/tests/data/test_img.jpeg
```

## Validate

The E2E builds the manifest bundle, runs `trtmc detect` and compares the
detections with the transformers `RTDetrForObjectDetection` reference: the same
detection count, matched box IoU of at least 0.5 and score error of at most
0.05. The checkpoint comes from the Hugging Face cache at the pinned revision,
or from `TRTMC_RT_DETR_MODEL_DIR`.

```bash
export TRTMC_BINARY="$PWD/build/trtmc"
export TRTMC_RUNTIME_ROOT="$PWD/build"
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/rt_detr/tests --e2e-model rt_detr -q
ctest --test-dir build -R '^rt_detr_' --output-on-failure
```

## Quantization

FP8 and NVFP4 are not used; the build rejects quantization. This was not
measured on GPU for this family.

- Of the 77M weights, 67M (87%) are convolutions (ResNet-101-vd backbone,
  encoder fusion, input projections). The linear layers, the only part FP8
  would cover here, hold 9.4M (12%). TensorRT has no FP4 convolution, so NVFP4
  could reach only the same 12%.
- FP8 for `rt_detr_v2` (`PekingU/rtdetr_v2_r18vd`, the same detector design
  with a ResNet-18-vd backbone) was measured and not shipped: no part and no
  combination of parts is faster than fp16 beyond the run-to-run spread (0.98x
  to 1.03x on B200 and B300), the plan is only 3% smaller, and each quantized
  part moves 2 to 3 percent of the detections at the runtime score threshold.
  The linear GEMMs are small at batch 1 (300 queries, 400 tokens or 8400
  anchors) and close to the launch floor; see `families/rt_detr_v2/README.md`.
- This family has the larger ResNet-101-vd backbone, so the convolutions take
  an even larger share of the work.
