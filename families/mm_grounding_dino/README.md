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

## FP8 quantization

`--quantization fp8` quantizes the BERT text tower only, the Grounding DINO
text-tower recipe: query, key, value, attention output, intermediate and
output projections of its 12 layers (72 projections) get per-tensor FP8
weights (amax / 448, with a floor of 2^-24) and static activation scales from
`fp8_activation_scales.json` (ModelOpt `FP8_DEFAULT_CFG`, max calibration on
200 COCO validation images, 0 to 199, with four class names each). The Swin
backbone, the fusion and enhancer encoder, the deformable attention, the
decoder and the heads stay fp16.

Batch 1, 800 x 800, TensorRT 11.4 (fp16 is the default build):

| GPU | fp16 ms | FP8 ms | FP8 vs fp16 | bundle MiB fp16 / FP8 |
|---|---|---|---|---|
| B200 | 29.66 | 29.64 | 1.00x | 732.3 / 652.2 |
| B300 | 29.59 | 29.52 | 1.00x | 736.7 / 655.1 |

The gain is size (-11%). On the 100 held-out images the FP8 engine finds
99.1% / 97.8% of the PyTorch detections (mean IoU 0.990, AP50 86.4); no
non-finite output. The text tower is a small share of the 30 ms: Swin-L at
800 x 800 and the deformable encoder and decoder take the rest, and the
Grounding DINO study found the other parts lose precision or recall in FP8.

### NVFP4

Not built: the text tower is not the time, and the other parts already lose
quality in FP8.
