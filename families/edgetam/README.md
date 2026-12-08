# EdgeTAM Family

Self-contained TensorRT-Model-Connect family for EdgeTAM prompted image
segmentation (`EdgeTamModel`, checkpoint `onnx-community/EdgeTAM-ONNX`).

## Supported Tasks

- `image_points_to_masks` (default): one RGB image plus foreground/background
  point prompts in original-image pixel coordinates, returning 3 candidate mask
  logits at original-image resolution, 3 predicted IoU scores, and 256x256
  low-resolution mask logits.
- `image_box_to_masks`: one RGB image plus an XYXY pixel box prompt, returning
  the same typed mask bundle through the public C and C++ SDKs.

## Architecture and Precision

- The checkpoint's `onnx/vision_encoder.onnx` and
  `onnx/prompt_encoder_mask_decoder.onnx` files are used as validated weight and
  topology containers; both TensorRT engines are authored explicitly as
  `STRONGLY_TYPED` networks via the TensorRT Python API.
- `fp32` (default) disables TF32 to match the FP32 ONNX reference closely.
- `fp16` runs convolutions and linear projections in FP16 while keeping
  numerically sensitive operations in FP32: Squeeze-Excitation global spatial
  `ReduceMean`, `Sigmoid`, GELU (`Div`/`Erf`/`Add`/`Mul`), FPN `Resize`,
  prompt Fourier positional encoding, all `LayerNormalization` layers,
  attention score products, `Softmax`, attention value accumulation, and the
  final hypernetwork mask dot product and output heads.

## Third-Party Assets and Notices

Test image provenance and license terms are listed in `ASSET_LICENSES.md`.
Adapted image-resampling notices are in `families/edgetam/NOTICE`.
