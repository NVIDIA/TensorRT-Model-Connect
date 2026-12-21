# I-JEPA

This family supports [facebook/ijepa_vith14_1k](https://huggingface.co/facebook/ijepa_vith14_1k)
(`IJepaModel`) as a single TensorRT engine serving `image_to_token_and_pooled_features`
(default), `image_to_token_features`, and `image_to_pooled_features`. One forward pass
produces the 256 normalized patch token features (`16 x 16` grid of `14 x 14` patches, no
class token) and their unnormalized mean-pooled feature vector (`pooling="mean"`,
`normalization="none"`), matching the upstream model card's `last_hidden_state.mean(dim=1)`.

Build with `--precision fp32` (TF32 disabled). The strongly typed FP32 graph uses exact
error-function GELU, explicit FP32 LayerNorm, and pre-scaled FP32 multi-head self-attention;
the runtime reproduces `ViTImageProcessor`'s direct `224 x 224` 8-bit Pillow bilinear resize
and normalization (`mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`) and accumulates patch-mean
pooling in FP64. Batch size is 1.

The upstream `facebook/ijepa_vith14_1k` checkpoint is distributed under CC-BY-NC-4.0
(non-commercial). See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test image.
