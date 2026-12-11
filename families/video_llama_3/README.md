# VideoLLaMA3 projected image features

This family builds the image path of `lkhl/VideoLLaMA3-2B-Image-HF` at revision
`8694f8ccf5df92ac306ed46149e1e96cb319d90e` for
`image_to_spatial_features`, FP32, batch one, and one GPU.
It includes all 27 vision blocks, two-dimensional rotary positions,
tanh-GELU encoder MLPs, final LayerNorm, and the complete two-layer
exact-GELU multimodal projector. One image uses merge size one, so the
upstream pixel-unshuffle interpolation preserves the feature grid.

The native Task accepts 224x224 float32 RGB HWC images in `[0,1]`.
At this size the official dynamic image processor preserves dimensions,
uses a 16x16 patch grid, and normalizes RGB with mean/std 0.5.
The native runtime quantizes source pixels to uint8 before normalization.
The output is an `image_features` map of shape `1536 x 16 x 16`, stride 14,
with an identity source-to-processed transform. Other image dimensions,
video input, and language generation are outside this fixed-grid slice.

The direct test compares two images against the independent Transformers 5.2
`VideoLlama3Model.get_image_features` output and the published processor
defaults at `atol=0.001`, `rtol=0.0001`. A CPU preprocessing test independently
unpacks the reference's patch layout and compares the native CHW binding.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/video_llama_3/tests --e2e-model video_llama_3 -q
```

Set `TRTMC_VIDEO_LLAMA_3_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
