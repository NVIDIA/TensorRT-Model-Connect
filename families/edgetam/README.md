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

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The fp16 build is the fastest option.

- EdgeTAM is small: about 14M weights in total. The weights come from the
  ONNX files of `onnx-community/EdgeTAM-ONNX`; no FP8 or NVFP4 checkpoint of
  EdgeTAM exists, so FP8 would need self-quantization with calibration.
- The image encoder is a RepViT-M1 backbone with an FPN neck on a 1024 x 1024
  image. Its convolutions are depthwise 3 x 3 convolutions and narrow 1 x 1
  convolutions (48 to 384 channels). For this kind of network FP8 was slower
  than fp16 in this repository: 0.89x to 0.94x for MobileNetV3 and 0.94x to
  0.99x for EfficientNet-B0, with 0.9 and 1.6 ImageNet top-1 points lost
  (`timm_mobilenetv3`, `timm_efficientnet`, TensorRT 11.4).
- The prompt encoder and mask decoder are a two-layer transformer of width
  256 over 4096 image tokens and a few prompt tokens; their GEMMs are small.
- For the larger SAM2 Hiera encoder, FP8 gave only 1.02x over bf16 on B200,
  was close to or slower than fp16, and made the masks clearly worse
  (`sam2`).
- NVFP4: TensorRT has no FP4 convolution, and the linears are too small for
  4-bit weights to save time.
