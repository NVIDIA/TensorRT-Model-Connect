# OmDet-Turbo

Self-contained TensorRT-Model-Connect family for
[omlab/omdet-turbo-swin-tiny-hf](https://huggingface.co/omlab/omdet-turbo-swin-tiny-hf)
(`OmDetTurboForObjectDetection`, `model_type="omdet-turbo"`).

## Supported Task

- `image_text_to_boxes` (`trtmc::ImageTextToBoxes`): zero-shot open-vocabulary
  object detection returning pixel-space `xyxy` bounding boxes, class labels,
  and confidence scores.

## Bundle Layout

- `text_encoder.plan`: CLIP text encoder and `text_projection` (dynamic batch).
- `detector.plan`: Swin-Tiny vision backbone, hybrid AIFI/FPN/PAN encoder,
  and 6-layer deformable transformer decoder (dynamic class count).
- `tokenizer.json`: validated CLIP BPE vocabulary and merges.
- `runtime.json`: preprocessing, tensor dimensions, and default postprocessing thresholds.

## Precision

Both engines build in FP16 by default; `--precision fp32` keeps the FP32
engines. The engine inputs and outputs stay FP32. LayerNorm statistics, the
anchor and box coordinates and their inverse sigmoid run in FP32, because
squared deviations and the invalid-anchor sentinel exceed the FP16 range.

Measured with TensorRT 11.5 at 640x640 with a 20-class prompt (GPU time of one
request: task prompt, class prompts and detector):

| GPU | FP32 | FP16 | Speedup |
|---|---|---|---|
| B200 | 12.96 ms | 3.09 ms | 4.2x |
| B300 | 12.37 ms | 3.00 ms | 4.1x |

The bundle shrinks from 503 to 248 MiB. On 100 COCO validation images with the
same prompt, the FP16 engine matches 605 to 608 of the 617 Transformers FP32
detections (same label, IoU at least 0.5; the FP32 engine matches 607) with a
mean IoU of 0.991 to 0.992 (FP32 engine 0.993); no output is non-finite.

## Runtime Options

- `score_threshold` (`float`, `[0, 1]`, default `0.3`): minimum sigmoid score.
- `nms_threshold` (`float`, `[0, 1]`, default `0.5`): per-class NMS IoU threshold.
- `max_num_det` (`int`, `>= 1`, default `num_queries`): top-k proposals before filtering.
- `task` (`string`, optional): explicit task prompt overriding `"Detect <classes>."`.

Prompt strings list comma-separated target class names (e.g. `"car, mountain, sky"`).

## Assets

See the repository root `ASSET_LICENSES.md` for test-image provenance and licensing.
