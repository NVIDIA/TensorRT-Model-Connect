# VIP-LLaVA projected multi-level image features

This family builds the image path of `llava-hf/vip-llava-7b-hf` at revision
`d060fe36b7e550f6884342432561ea6afaea8482` for
`image_to_spatial_features`, batch one, and one GPU. Builds use FP16 by
default; `--precision fp32` and `--precision bf16` also build.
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
and projector to reduce rounding drift across hosts. The FP16 case runs the
same three images and must keep every feature map within 0.08 relative L2
error (error norm over reference norm) and above 0.997 cosine similarity of
the reference; the FP8 case uses the same bounds (it measures at most 0.063
and at least 0.998), and FP8 builds with the activation scales multiplied by
0.1 or 0.3 fail them. CPU tests compare native preprocessing.
The builder reads only vision/projector tensors from the indexed shards.

## Precision

In 16-bit builds the CLIP projections, the two attention products and the
projector linears run in the build type with FP32 accumulation. The pixels,
patch convolution, embeddings, residual stream, LayerNorms, attention scaling
and softmax, QuickGELU, the projector GELU and the features stay FP32; with a
16-bit residual stream the features drift twice as far from the FP32 model.
The bundle layout and native runtime are the same for every precision.

TensorRT 11.5.0.63, batch one, one GPU, median of interleaved rounds:

| GPU | Build | Image | Plan |
|---|---|---|---|
| B200 | FP32 | 13.03 ms | 1255 MiB |
| B200 | FP16 (default) | 1.39 ms (9.4x) | 633 MiB |
| B300 | FP32 | 11.49 ms | 1255 MiB |
| B300 | FP16 (default) | 1.28 ms (9.0x) | 633 MiB |

Quality against Transformers FP32 on 48 COCO 2017 validation images
(center crop to 336) plus noise, black and white images. Relative L2 is the
feature-map error norm over the reference norm; Transformers FP16 itself is
at 0.048 mean.

| Build | Relative L2 mean / max | Cosine min | Non-finite |
|---|---|---|---|
| FP32 | 0.0000 / 0.0002 | 1.0000 | 0 |
| FP16 | 0.050 / 0.099 | 0.9951 | 0 |
| BF16 | 0.085 / 0.137 | 0.9906 | 0 |
| FP16 with a 16-bit residual stream (not used) | 0.089 / 0.151 | 0.9886 | 0 |

B200 and B300 give the same numbers to the digits shown (BF16 measured on B300).

FP16 is the default; BF16 has 1.7 times the FP16 error.

## Quantization

`--quantization fp8` (with `--precision fp16` or `bf16`) quantizes the two
projector linears of the original checkpoint while the plan is built: W8A8 FP8
with per-tensor scales. Weight scales come from the weights; the two static
activation scales are in `fp8_activation_scales.json`, calibrated once by
`calibrate_scales.py` (input amax over 256 COCO 2017 images, not the
evaluation images); users do not run calibration. The CLIP tower keeps the
build precision: FP8 on all its attention and MLP linears moves the features
0.35 relative L2 from the FP32 model (seven times the FP16 error) for a 1.13x
to 1.14x faster image, and FP8 on only the q/k/v or only the first MLP
linears still gives 0.24 to 0.27.

| GPU | Build | Image | Plan | Relative L2 mean / max | Cosine min |
|---|---|---|---|---|---|
| B200 | FP16 | 1.39 ms | 633 MiB | 0.050 / 0.099 | 0.9951 |
| B200 | FP8 projector | 1.36 ms (1.03x) | 597 MiB | 0.057 / 0.102 | 0.9948 |
| B300 | FP16 | 1.28 ms | 633 MiB | 0.050 / 0.099 | 0.9951 |
| B300 | FP8 projector | 1.26 ms (1.01x) | 597 MiB | 0.057 / 0.102 | 0.9948 |

FP8 keeps the FP16 speed, saves 6% of the plan and adds little error; no
engine produced a non-finite value.

After configuring the repository's native build, build the VIP-LLaVA plugin
before running the checkpoint test.

```bash
cmake --build "$TRTMC_BUILD_DIR" --target trtmc_model_vipllava
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/vipllava/tests --e2e-model vipllava -q
```

Set `TRTMC_VIPLLAVA_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
