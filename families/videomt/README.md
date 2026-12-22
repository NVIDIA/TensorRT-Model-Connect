# VidEoMT

The `videomt` family supports [VidEoMT-S on YouTube-VIS 2019](https://huggingface.co/tue-mps/videomt-dinov2-small-ytvis2019)
in fp16 (default) or fp32 through the `image_to_semantic_segmentation` Task. Each RGB image is
processed as one frame with fresh model queries. The output is a source-resolution
map of zero-based YouTube-VIS foreground class IDs. The reference semantic
projection assigns the highest-scoring foreground class to each pixel.

The engine runs the transformer and composes class scores on the mask grid.
The runtime resizes the entire input to the processor canvas and interpolates the
class scores to the input dimensions before selecting labels. The CLI and the C
and C++ semantic-segmentation APIs share this runtime path. The family accepts
images up to 4,096 pixels per side and 4,194,304 pixels in area.

Use the checkpoint's `config.json`, `video_preprocessor_config.json`,
and `model.safetensors` from the revision specified in the E2E manifest.

```sh
trtmc build --model-dir <checkpoint> --family videomt --output videomt.bundle
trtmc segment videomt.bundle --image <image.png>
```

## Precision

The default build is fp16; `--precision fp32` builds the previous fp32 engine
(TF32 off). In fp16 the engine input and output stay float32, the patch
embedding, position add and class and register tokens are float32, the layer
norms take their statistics in float32, and the score composition (class
softmax, mask sigmoid and their product) is float32. The transformer layers and
the mask and class heads run in fp16.

TensorRT 11.5, batch 1, one 640 x 640 frame (median of 9 rounds of 100 runs):

| GPU | fp32 ms | fp16 ms | Speedup | Plan fp32 / fp16 (MiB) |
|---|---|---|---|---|
| B200 | 5.57 | 0.94 | 5.9x | 92.7 / 49.8 |
| B300 | 5.06 | 0.86 | 5.9x | 92.7 / 51.4 |

Quality on 200 ImageNet validation images, fp16 engine against the PyTorch
fp32 model (TF32 off), labels taken on the 160 x 160 mask grid: 99.98% of the
pixels whose reference score is at least 0.5 get the same class (worst image
98.7%), 99.8% of all pixels (the rest are low-score background pixels where
all class scores are close), largest score error per image 0.01 on average and
0.35 on the worst image, no non-finite output; B200 and B300 agree. Keeping
the heads in fp32 changed none of these numbers and was 1.5x slower, so they
stay fp16. The fp16 E2E case checks pixel accuracy >= 0.995 and mIoU >= 0.98
(measured 0.9992 and 0.9978).

## FP8 quantization study (not shipped)

FP8 was measured on TensorRT 11.5 and is not shipped: it is at most 1.10x
faster than the fp16 default and it changes the segmentation much more than
fp16 does. Setup: weights quantized at build time (per-tensor scale amax / 448),
static per-tensor activation scales from ModelOpt `FP8_DEFAULT_CFG` (max
calibration) on 200 ImageNet validation images, `activation -> Quantize ->
Dequantize (fp16) -> MatMul` on the encoder linears, everything else as in the
fp16 build. No projection was an outlier (largest input amax 74, layer 4
`fc2`, 15x the median of its kind). Quality uses 200 other ImageNet images
against the PyTorch fp32 model, as above; "fg" is the share of pixels with a
reference score of at least 0.5 that keep their class.

| Encoder linears in FP8 | B200 ms (vs fp16) | B300 ms (vs fp16) | Plan MiB | fg mean / worst image | All pixels | Score error per image, mean / worst |
|---|---|---|---|---|---|---|
| none (fp16 default) | 0.943 | 0.865 | 51.4 | 99.98% / 98.7% | 99.8% | 0.012 / 0.35 |
| q, k, v, out, fc1, fc2 | 0.934 (1.01x) | 0.800 (1.08x) | 30.8 | 96.0% / 0% | 94.0% | 0.25 / 1.40 |
| q, k, v, out, fc1 | 0.947 (1.00x) | 0.824 (1.05x) | 37.7 | 98.0% / 0% | 94.0% | 0.22 / 1.84 |
| q, k, v, out | 0.967 (0.98x) | 0.881 (0.98x) | 45.0 | 97.4% / 2% | 95.8% | 0.20 / 1.14 |
| fc1, fc2 | - | 0.783 (1.10x) | 37.2 | 99.0% / 10% | 96.2% | 0.17 / 1.14 |
| fc1 | - | 0.814 (1.06x) | 44.1 | 98.8% / 0% | 96.2% | 0.13 / 0.79 |
| fc2 | - | 0.874 (0.98x) | 45.0 | 98.2% / 7% | 97.3% | 0.12 / 0.87 |
| all six, layers 0 to 8 (query layers stay fp16) | 0.933 (1.01x) | 0.818 (1.06x) | 36.3 | 97.2% / 0% | 94.0% | 0.25 / 1.60 |
| all six, layers 0 to 5 | - | 0.831 (1.04x) | 41.2 | 99.2% / 35% | 96.0% | 0.21 / 1.46 |

Plan sizes are from B300; "-" means run on B300 only (B300 speed-ups use the
fp16 time of the same run). In every FP8 layout the worst image keeps at most
35% of its confident pixels (fp16: 98.7%), and the mean score error is 10x to
20x the fp16 error. A broken build (activation scales x0.1 and x0.3)
drops to 33% and 58% fg agreement, so the loss is not a wiring error. fp32
work with FP8 linears is 1.6x faster than the fp32 engine but 3.7x slower than
fp16 at the same quality as fp16 + FP8, so it is not an option either.

See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for fixture provenance and
[NOTICE](NOTICE) for adapted resampling code.
