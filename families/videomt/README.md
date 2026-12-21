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

See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for fixture provenance and
[NOTICE](NOTICE) for adapted resampling code.
