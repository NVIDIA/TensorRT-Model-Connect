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

## FP8 quantization study (not shipped)

FP8 on top of the FP16 default was measured with TensorRT 11.5 on B200 and B300
and is not shipped: the detector gets at most 1.05x faster, a request no more
than 1.03x, and FP8 loses 2x to 3x more detections than FP16 against the
Transformers FP32 model.

Setup: self-quantized from the checkpoint weights (per-tensor FP8 weights for
linears, per-output-channel for convolutions), static per-tensor activation
scales (`amax / 448`, max over 64 COCO images with the 20-class prompt), FP8
Quantize and Dequantize in front of the layer, FP16 Dequantize. The Swin patch
embedding, the deformable sampling offsets and attention weights, the heads and
the text encoder stay FP16. Speed is the GPU time of a 640x640 request with a
20-class prompt; quality is on 100 other COCO validation images against 617
Transformers FP32 detections (same label, IoU at least 0.5).

| Quantized layers | Detector B200 / B300 | Request B200 / B300 | Bundle | Matched B200 / B300 | Mean IoU | Mean score error |
|---|---|---|---|---|---|---|
| none (FP16) | 1.86 / 1.81 ms | 3.09 / 3.00 ms | 248 MiB | 605-607 / 606-608 | 0.991-0.992 | 0.005 |
| Swin linears (51) | 1.82 / 1.72 ms | 3.07 / 2.92 ms | 222 MiB | 591 / 590 | 0.985 | 0.012 |
| AIFI linears and FPN/PAN convolutions (45) | 1.87 / 1.81 ms | 3.01 / 3.00 ms | 237 MiB | 592 / 595 | 0.987-0.989 | 0.010 |
| Swin, AIFI and FPN/PAN (96) | 1.86 / 1.72 ms | 3.13 / 2.98 ms | 211 MiB | 588 / 589 | 0.983 | 0.014 |
| Decoder linears (48) | 1.86 / 1.80 ms | 3.11 / 2.99 ms | 241 MiB | 597 / 598 | 0.989 | 0.012 |

The FP8 plans run FP8 GEMMs and convolutions (plan inspector), and no output is
non-finite. The FP16 GEMMs are already small at 640x640 (the detector takes
under 2 ms), so the FP8 Quantize kernels cancel most of the gain; only the
bundle gets up to 15% smaller.

## Runtime Options

- `score_threshold` (`float`, `[0, 1]`, default `0.3`): minimum sigmoid score.
- `nms_threshold` (`float`, `[0, 1]`, default `0.5`): per-class NMS IoU threshold.
- `max_num_det` (`int`, `>= 1`, default `num_queries`): top-k proposals before filtering.
- `task` (`string`, optional): explicit task prompt overriding `"Detect <classes>."`.

Prompt strings list comma-separated target class names (e.g. `"car, mountain, sky"`).

## Assets

See the repository root `ASSET_LICENSES.md` for test-image provenance and licensing.
