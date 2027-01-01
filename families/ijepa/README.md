# I-JEPA

This family supports [facebook/ijepa_vith14_1k](https://huggingface.co/facebook/ijepa_vith14_1k)
(`IJepaModel`) as a single TensorRT engine serving `image_to_token_and_pooled_features`
(default), `image_to_token_features`, and `image_to_pooled_features`. One forward pass
produces the 256 normalized patch token features (`16 x 16` grid of `14 x 14` patches, no
class token) and their unnormalized mean-pooled feature vector (`pooling="mean"`,
`normalization="none"`), matching the upstream model card's `last_hidden_state.mean(dim=1)`.

The default build is `--precision fp16`: the projections and the pre-scaled multi-head
self-attention run in fp16, while the pixel input, the patch embedding, the residual stream,
every LayerNorm, the exact error-function GELU and the output stay FP32 (an fp16 GELU lowered
the token cosine against FP32 to 0.995 on B300). `--precision fp32` (TF32 disabled) builds
the strongly typed FP32 graph with the same structure. The engine input and output are FP32
in both builds. The runtime reproduces `ViTImageProcessor`'s direct `224 x 224` 8-bit Pillow
bilinear resize and normalization (`mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`) and
accumulates patch-mean pooling in FP64. Batch size is 1.

## Performance

TensorRT 11.5.0.63, batch 1, engine GPU time per call (median of five runs of 100 calls):

| GPU | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 9.97 ms | 1.45 to 1.46 ms | 6.8x |
| B300 | 9.58 ms | 1.36 to 1.38 ms | 6.9x to 7.0x |

The plan shrinks from 2408 to 1208 MiB. Against the FP32 Transformers model on 64 COCO
validation images (256 x 1280 token features and the mean-pooled vector per image):

| Metric | fp32 | fp16 B200 | fp16 B300 |
|---|---|---|---|
| Token cosine, mean / lowest | 1.00000 / 1.00000 | 0.99983 / 0.99887 | 0.99933 / 0.99657 |
| Pooled cosine, mean / lowest | 1.000000 / 1.000000 | 0.999997 / 0.999971 | 0.999988 / 0.999917 |
| Imagenette kNN top-1 (200 queries) | 91.5% | 91.5% | 91.5% |

kNN: mean-pooled features, cosine 20-nearest-neighbor vote over 400 bank images of the
`frgfm/imagenette` validation split (40 per class); the fp16 engines predict the same class
as FP32 for every query. No output was non-finite.

The upstream `facebook/ijepa_vith14_1k` checkpoint is distributed under CC-BY-NC-4.0
(non-commercial). See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test image.
