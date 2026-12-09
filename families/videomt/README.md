# VidEoMT

The `videomt` family supports [VidEoMT-S on YouTube-VIS 2019](https://huggingface.co/tue-mps/videomt-dinov2-small-ytvis2019)
at FP32 through the `image_to_semantic_segmentation` Task. Each RGB image is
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
trtmc build --model-dir <checkpoint> --family videomt --precision fp32 --output videomt.bundle
trtmc segment videomt.bundle --image <image.png>
```

See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for fixture provenance and
[NOTICE](NOTICE) for adapted resampling code.
