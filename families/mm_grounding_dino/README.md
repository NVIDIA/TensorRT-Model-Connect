# MM Grounding DINO

This family builds [MM Grounding DINO Large All](https://huggingface.co/openmmlab-community/mm_grounding_dino_large_all)
for the `image_text_to_boxes` Task. It uses the checkpoint's Swin-L image
backbone, BERT text encoder, and five-level deformable detector. The runtime
accepts one image and a period-delimited text prompt, and returns boxes in the
input image's pixel coordinates with scores and decoded labels.

The TensorRT build uses fp16 by default (`--precision fp32` for the fp32
engine), a fixed square image size (800 by default), and the checkpoint's
256-token prompt limit. Asset provenance is listed in
[`ASSET_LICENSES.md`](../../ASSET_LICENSES.md).

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the previous
fp32 engine (TF32 off). The fp16 build keeps the layer-norm statistics, the
contrastive logits and the box logit clamp in fp32. Batch 1, 800 x 800,
TensorRT 11.4:

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | bundle MiB fp32 / fp16 |
|---|---|---|---|---|
| B200 | 103.0 | 29.66 | 3.5x | 1447.5 / 732.3 |
| B300 | 98.51 | 29.59 | 3.3x | 1447.4 / 736.7 |

On 100 held-out COCO validation images (2000 to 2099, each prompted with up to
three of its classes plus one absent class, box threshold 0.3, text threshold
0.25, native runtime) the fp16 engine finds 98.9% / 98.0% (precision / recall)
of the PyTorch fp32 detections with mean box IoU 0.991; AP50 against the COCO
boxes 86.6 against 86.3 for PyTorch; no non-finite output.
