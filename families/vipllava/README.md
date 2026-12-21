# VIP-LLaVA projected multi-level image features

This family builds the image path of `llava-hf/vip-llava-7b-hf` at revision
`d060fe36b7e550f6884342432561ea6afaea8482` for
`image_to_spatial_features`, FP32, batch one, and one GPU.
It implements CLIP patch/class/position embeddings, pre-normalization,
QuickGELU vision blocks, the five feature taps, class-token removal,
ordered channel concatenation, learned projector LayerNorm, and the
complete two-layer exact-GELU projector. The output is one
`image_features` map of shape `4096 x 24 x 24`, stride 14.

The reference contract is Transformers 5.2. Its `VipLlavaConfig` uses
`vision_feature_layers=[-2,-5,-8,-11,6]` when that plural field is absent,
and its projector always applies its learned LayerNorm. The checkpoint's
legacy singular `vision_feature_layer` and boolean `projector_layernorm`
do not replace those reference operations.

The native Task accepts only 336x336 float32 RGB HWC images in `[0,1]`.
At this size the complete published CLIP processor preserves the image
and crop dimensions. Native pixels are quantized to uint8 and normalized
with the checkpoint CLIP means and deviations. The source transform is
identity. Other input sizes and language generation are outside this slice.

The direct test compares two generated images and a licensed vehicle photograph
with the independent Transformers 5.2
`VipLlavaModel.get_image_features` and the published processor at
`atol=0.001`, `rtol=0.0001`. The CPU reference uses FP64 for the vision tower
and projector to reduce rounding drift across hosts. CPU tests compare native
preprocessing.
The builder reads only vision/projector tensors from the indexed shards.

After configuring the repository's native build, build the VIP-LLaVA plugin
before running the checkpoint test.

```bash
cmake --build "$TRTMC_BUILD_DIR" --target trtmc_model_vipllava
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/vipllava/tests --e2e-model vipllava -q
```

Set `TRTMC_VIPLLAVA_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
