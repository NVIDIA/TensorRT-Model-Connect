# EdgeTAM Video (`edgetam_video`)

Self-contained TensorRT family for Hugging Face `EdgeTamVideoModel` checkpoints
(`model_type = "edgetam_video"`, such as `yonigozlan/EdgeTAM-hf`).

## Capabilities

- **Semantic Tasks**:
  - `frames_points_to_mask_tracks` (default)
  - `frames_box_to_mask_tracks`
  - `frames_mask_to_mask_tracks`
- **Interactive session operations**: point replacement/append, box prompts with
  optional correction points, original-resolution binary mask prompts, forward
  and backward clip propagation, object removal, and session reset.
- **Precisions**: `fp32` (default) and `fp16` (`STRONGLY_TYPED` TensorRT engines
  with FP32 reductions, normalization, nonlinearities, attention softmax/products,
  and prediction heads).
- **CLI**: `trtmc edgetam_video track BUNDLE --frame FRAME0 [--frame FRAME1 ...] ...`
- **Local CTest**: build `trtmc_model_edgetam_video`, `test_edgetam_video_cli`, and
  `test_edgetam_video_runtime`, then run `ctest --test-dir <build> -R edgetam_video --output-on-failure`.

## Provenance, Trust Boundary, and Licenses

- Serialized TensorRT engine plans inside `.bundle` files are executable host
  artifacts governed by the repository's caller trust boundary
  (<https://nvidia.github.io/TensorRT-Model-Connect/getting-started/project-overview/#trust-boundary>)
  and NVIDIA TensorRT security guidance; both CLI (`BUNDLE` and `--runtime-root`)
  and C/C++ SDK callers must establish bundle and runtime library trust before
  loading.
- Third-party resampling and model-reference notices live in `NOTICE` and are
  installed under `${CMAKE_INSTALL_DATADIR}/trtmc/families/edgetam_video/NOTICE`.
- Test media provenance is recorded in the repository root `ASSET_LICENSES.md`.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The fp16 build is the fastest option.

- EdgeTAM is small: 13.9M fp32 weights in `yonigozlan/EdgeTAM-hf`. No FP8 or
  NVFP4 checkpoint of EdgeTAM exists, so FP8 would need self-quantization with
  calibration.
- The vision encoder is a RepViT-M1 backbone with an FPN neck on 1024 x 1024
  frames. Its convolutions are depthwise 3 x 3 convolutions and narrow 1 x 1
  convolutions (48 to 384 channels). For this kind of network FP8 was slower
  than fp16 in this repository: 0.89x to 0.94x for MobileNetV3 and 0.94x to
  0.99x for EfficientNet-B0, with 0.9 and 1.6 ImageNet top-1 points lost
  (`timm_mobilenetv3`, `timm_efficientnet`, TensorRT 11.4).
- The memory attention has 2 layers of width 256 (MLP width 2048) over 4096
  frame tokens; the memory encoder and mask decoder are smaller. These GEMMs
  are small, and the attention softmax and products already stay fp32 in the
  fp16 build.
- For the larger SAM2 Hiera encoder, FP8 gave only 1.02x over bf16 on B200,
  was close to or slower than fp16, and made the masks clearly worse
  (`sam2`). In video tracking each frame's mask is written into the memory
  for the next frames, so mask errors add up over a clip.
- NVFP4: TensorRT has no FP4 convolution, and the linears are too small for
  4-bit weights to save time.
