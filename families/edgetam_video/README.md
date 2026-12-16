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
