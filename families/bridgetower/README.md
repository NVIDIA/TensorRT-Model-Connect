# BridgeTower Model Family

Self-contained TensorRT Model Connect family for BridgeTower vision-language checkpoints
(including `BridgeTower/bridgetower-large-itm-mlm-itc`).

## Tasks

One bundle exports three TensorRT engines (`vision.plan`, `text.plan`, `cross_modal.plan`) and
serves up to four semantic Tasks depending on the heads present in the checkpoint:

- `text_image_to_relevance` (default): image-text matching logit (`itm_score(pooler_output)[1]`)
- `image_text_to_embedding`: L2-normalized joint cross-modal contrastive embedding
  (`itc_cross_modal_head(pooler_output)`)
- `image_to_embedding`: L2-normalized uni-modal image contrastive embedding (`itc_image_head`)
- `text_to_embedding`: L2-normalized uni-modal text contrastive embedding (`itc_text_head`)

Supported precision: `fp32` (native checkpoint precision, with strongly-typed FP32 graphs,
row-scaled overflow-safe LayerNorm, pre-scaled attention, NaN-safe boolean attention masking, and
scaled FP64 L2 normalization in the C++ runtime). Image inputs follow the decoded RGB8 contract:
float32 samples in `[0, 1]` are rounded to the nearest 8-bit byte before Pillow 13.0.0 bicubic
resampling.

## Quickstart

```bash
trtmc build BridgeTower/bridgetower-large-itm-mlm-itc --precision fp32 -o bridgetower.bundle
trtmc rerank bridgetower.bundle --task text_image_to_relevance \
  --query "a photo of a car" --image families/bridgetower/tests/data/test_img.png
trtmc embed bridgetower.bundle --task image_text_to_embedding \
  --image families/bridgetower/tests/data/test_img.png --text "a photo of a car"
```

## Assets and Licenses

See `ASSET_LICENSES.md` for test-asset provenance and `NOTICE` for third-party code attribution.
