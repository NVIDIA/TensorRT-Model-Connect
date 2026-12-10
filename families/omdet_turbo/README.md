# OmDet-Turbo

Self-contained TensorRT-Model-Connect family for
[omlab/omdet-turbo-swin-tiny-hf](https://huggingface.co/omlab/omdet-turbo-swin-tiny-hf)
(`OmDetTurboForObjectDetection`, `model_type="omdet-turbo"`).

## Supported Task

- `image_text_to_boxes` (`trtmc::ImageTextToBoxes`): zero-shot open-vocabulary
  object detection returning pixel-space `xyxy` bounding boxes, class labels,
  and confidence scores.

## Bundle Layout

- `text_encoder.plan`: FP32 CLIP text encoder and `text_projection` (dynamic batch).
- `detector.plan`: FP32 Swin-Tiny vision backbone, hybrid AIFI/FPN/PAN encoder,
  and 6-layer deformable transformer decoder (dynamic class count).
- `tokenizer.json`: validated CLIP BPE vocabulary and merges.
- `runtime.json`: preprocessing, tensor dimensions, and default postprocessing thresholds.

## Runtime Options

- `score_threshold` (`float`, `[0, 1]`, default `0.3`): minimum sigmoid score.
- `nms_threshold` (`float`, `[0, 1]`, default `0.5`): per-class NMS IoU threshold.
- `max_num_det` (`int`, `>= 1`, default `num_queries`): top-k proposals before filtering.
- `task` (`string`, optional): explicit task prompt overriding `"Detect <classes>."`.

Prompt strings list comma-separated target class names (e.g. `"car, mountain, sky"`).

## Assets

See the repository root `ASSET_LICENSES.md` for test-image provenance and licensing.
