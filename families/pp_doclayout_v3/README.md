# PP-DocLayoutV3

This family builds `PaddlePaddle/PP-DocLayoutV3_safetensors` as one native
TensorRT engine for `document_layout`, with batch one, FP32, and an 800 × 800
network input. The HGNetV2 backbone, hybrid encoder, mask-enhanced references,
deformable decoder, mask head, and pairwise reading-order head belong to this
family. Quantization and other precisions are rejected.

The native `IDocumentLayout::analyze_layout` input is HWC RGB floats in [0, 1].
The result contains regions in logical reading order, each with a class ID,
score, box, and contour polygon in original-image pixels. Region labels are
the checkpoint's `id2label` mapping. The runtime performs bicubic
resize and mask contour extraction; it does not execute Python.

The CI and development Docker images include the native OpenCV core and imgproc
development packages. For a host build, install them before CMake configuration,
for example `libopencv-core-dev libopencv-imgproc-dev` on Ubuntu.
The family target is omitted when these optional dependencies are absent.
The Transformers reference postprocessor also needs the Python `cv2` module,
which the native development packages do not provide. This family's
`requirements.txt` declares `opencv-python-headless` for it; the shared CI image
does not install it, because OpenCV 4.13 requires NumPy 2 and several families
pin NumPy 1.

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  PaddlePaddle/PP-DocLayoutV3_safetensors --precision fp32 \
  --output pp-doclayout-v3.bundle
cmake --build build --target trtmc trtmc_backend_trt trtmc_model_pp_doclayout_v3
build/trtmc layout pp-doclayout-v3.bundle --runtime-root build --image document.png
```

The direct E2E test rebuilds the bundle and compares both the supplied document
and its horizontal mirror with Transformers 5.2.0. It checks class and reading
order, detection counts, score error, box IoU, and rasterized polygon IoU.
Install `tests/requirements.txt`, then set `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT`
before running `pytest families/pp_doclayout_v3/tests --e2e-model pp_doclayout_v3`.
Provision the exact checkpoint revision pinned in
`tests/manifests/pp-doclayout-v3.json` into the Hugging Face Hub cache first;
the test resolves that snapshot with `local_files_only=True`. Alternatively,
set `TRTMC_PP_DOCLAYOUT_V3_MODEL_DIR` to an existing local checkpoint directory
containing `config.json`.

The manifest's `external_files` declares the official model-card demonstration
document for CI's online asset-provisioning stage. Internal CI supplies that
asset directory through `TRTMC_PP_DOCLAYOUT_V3_MODEL_DIR`; the test keeps it
separate from the manifest-pinned Hub checkpoint. The image is absent from the
Hub snapshot and is downloaded at setup time, not redistributed in this repo:
`https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/layout_demo.jpg`.
The original file's SHA-256 is
`785b7d19f158dcb636342dd3378ed3a4cddb7333d2d71688f0baa5c25a88ad51`.
Default image resolution uses the manifest's declared path in CI's external-file
directory, the local checkpoint directory, and `/opt/trtmc-ci`, checking the
selected image with Pillow before use. For a local run,
`TRTMC_PP_DOCLAYOUT_V3_TEST_IMAGE` can select another image
path. No network download occurs during E2E. Invalid explicit paths and corrupt
default images fail without silently selecting another input.

## Quantization

FP8 and NVFP4 are not used; the build accepts only FP32 and rejects
quantization. This was not measured on GPU for this family.

- Of the 33M weights, 25.5M (77%) are convolutions (HGNetV2 backbone, encoder
  fusion, input projections). The linear layers (one encoder transformer layer,
  the 6-layer decoder of width 256 with 300 queries, the mask and reading-order
  heads) hold 7.6M. TensorRT has no FP4 convolution, so NVFP4 could reach only
  these linears, which are small GEMMs at batch 1.
- `rt_detr_v2` (the same hybrid encoder and deformable decoder design) ships
  `--quantization fp8` for 12 linears on its fp16 graph (the AIFI encoder layer
  and the value and output projections of the deformable cross-attention). It
  runs at the fp16 latency (1.00x to 1.01x on B200 and B300), makes the bundle
  2% to 3% smaller and keeps COCO AP; its convolutions have no FP8 path and
  stay fp16, and each quantized part moves 2 to 3 percent of the detections at
  the runtime score threshold. See `families/rt_detr_v2/README.md`.
