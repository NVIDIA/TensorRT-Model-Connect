# C-RADIO image feature extraction

This family builds [NVIDIA C-RADIO](https://huggingface.co/nvidia/C-RADIO)
at revision `c3ab05bfe0a70819f9af060dfb0424d12eaf03a4` as a single FP32
TensorRT engine. The engine accepts one 432 × 432 RGB image. Resize or crop
inputs to that size before submitting a request. The SDK accepts contiguous
HWC float32 RGB in [0, 1].

- `image_to_token_and_pooled_features` returns both outputs in one call.
- `image_to_token_features` returns a row-major 27 × 27 patch grid with
  1,280 features per patch.
- `image_to_pooled_features` returns the three teacher CLS representations
  concatenated in checkpoint order, for a 3,840-element vector.

The engine applies the checkpoint's input conditioning and aligned absolute
positional embeddings. The patch output excludes all class and register tokens.
The paired output is the default task. The E2E test compares both outputs
against the pinned official PyTorch implementation.
