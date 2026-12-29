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

Supported precisions: `fp16` (default) and `fp32` (native checkpoint precision, with
strongly-typed FP32 graphs, row-scaled overflow-safe LayerNorm, pre-scaled attention, NaN-safe
boolean attention masking, and TF32 off). Both use scaled FP64 L2 normalization in the C++
runtime. See [Precision](#precision). Image inputs follow the decoded RGB8 contract:
float32 samples in `[0, 1]` are rounded to the nearest 8-bit byte before Pillow 13.0.0 bicubic
resampling.

## Quickstart

```bash
trtmc build BridgeTower/bridgetower-large-itm-mlm-itc -o bridgetower.bundle
trtmc rerank bridgetower.bundle --task text_image_to_relevance \
  --query "a photo of a car" --image families/bridgetower/tests/data/test_img.png
trtmc embed bridgetower.bundle --task image_text_to_embedding \
  --image families/bridgetower/tests/data/test_img.png --text "a photo of a car"
```

## Precision

All three engines build in fp16 by default; `--precision fp32` builds the previous fp32
engines (TF32 off). In fp16 the projections, the attention and its mask run in fp16, while the
layer norms (TensorRT normalization layer, statistics in fp32), GELU, the residual stream, the
patch convolution, the poolers, the ITC / ITM heads and every engine input and output stay
fp32. On the evaluation images the largest activation is about 240, far below the fp16 limit.

One `text_image_to_relevance` request (vision + text + cross-modal engines, batch 1, an
11-token caption), TensorRT 11.5:

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | 512-token query fp32 / fp16 ms | bundle MiB fp32 / fp16 |
|---|---|---|---|---|---|
| B200 | 17.71 | 2.86 | 6.2x | 31.49 / 4.55 | 3330 / 1778 |
| B300 | 15.85 | 2.57 | 6.2x | 28.38 / 3.71 | 3330 / 1778 |

On 100 held-out COCO validation images (Karpathy-split captions), each scored against its own
caption and 9 other captions plus a long query (5 captions joined), fp16 against Transformers
fp32: ITM logit error mean 0.004 to 0.006, largest 0.03 to 0.07 (logits span -9.4 to 5.1);
the same top caption for every image; image, text and cross-modal embedding cosine at least
0.9991; image-to-text ITC retrieval over the 100 captions 88% top-1, as in fp32, with the same
pick for every image. No non-finite output.

## FP8 quantization

`--quantization fp8` (with the fp16 default precision) quantizes every attention and MLP
projection of the three stacks: the fused q/k/v `in_proj`, `out_proj`, `c_fc` and `c_proj` of
the 24 image-tower layers, query/key/value, the attention output, intermediate and output
dense layers of the 24 text-tower layers, and the same projections (self- and
cross-attention) of the 6 + 6 cross-modal layers, 360 in all. Weights are quantized per tensor
at build time (amax / 448, with a floor of 2^-24); activations use static per-tensor scales
from `fp8_activation_scales.json` (max calibration on 128 COCO validation images, each with
its caption, another image's caption, for every fourth image a long query and for every
eighth image a 512-token query; `calibrate_fp8_scales.py`). No projection is an outlier (all scales are within 20x of the
median of their kind). The patch convolution, embeddings, layer norms, attention matmuls,
GELU, the bridge and link projections, the poolers and the ITC / ITM heads stay as in fp16.

Batch 1, TensorRT 11.5, against the fp16 default on the same GPU type:

| GPU | fp16 ms | FP8 ms | FP8 vs fp16 | 512-token query fp16 / FP8 ms | bundle MiB fp16 / FP8 |
|---|---|---|---|---|---|
| B200 | 2.84 | 2.57 | 1.11x | 4.58 / 3.69 | 1778 / 1008 |
| B300 | 2.57 | 2.66 | 0.97x | 3.74 / 3.48 | 1778 / 1010 |

On the 100 held-out images (as in [Precision](#precision)) against Transformers fp32: the
same top caption for every image; ITM logit error mean 0.10, largest 1.6 (fp16: 0.004 and
0.07); embedding cosine mean 0.993 to 0.995, lowest 0.985; ITC image-to-text top-1 87%
(fp32: 88%), with the same pick for 99% of the images. No non-finite output. The plans run
e4m3 CUTLASS GEMMs for the quantized projections.

The premerge FP8 E2E case allows a text-embedding cosine of 0.95: its 512-token query (the
caption followed by one repeated word) gives 0.967 on B200 and B300. The same loss shows in
PyTorch with FP8 rounding of the text-tower projections only, spread over all projection
kinds; a 512-token query of real captions keeps 0.993.

## Assets and Licenses

See `ASSET_LICENSES.md` for test-asset provenance and `NOTICE` for third-party code attribution.
