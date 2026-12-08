# MM Grounding DINO

This family builds [MM Grounding DINO Large All](https://huggingface.co/openmmlab-community/mm_grounding_dino_large_all)
for the `image_text_to_boxes` Task. It uses the checkpoint's Swin-L image
backbone, BERT text encoder, and five-level deformable detector. The runtime
accepts one image and a period-delimited text prompt, and returns boxes in the
input image's pixel coordinates with scores and decoded labels.

The TensorRT build uses FP32, a fixed square image size (800 by default), and
the checkpoint's 256-token prompt limit. Asset provenance is listed in
[`ASSET_LICENSES.md`](../../ASSET_LICENSES.md).
