# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline Hugging Face reference for LW-DETR."""

from families.lw_detr.checkpoint import SCORE_THRESHOLD, TOP_K


def reference_detections(model_dir, image, device):
    import torch
    from transformers import AutoImageProcessor, LwDetrForObjectDetection

    model, loading = LwDetrForObjectDetection.from_pretrained(
        model_dir,
        local_files_only=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not any(
        loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
    ), loading
    model = model.to(device=device, dtype=torch.float32).eval()
    processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
        expected_logits = (1, model.config.num_queries, model.config.num_labels)
        expected_boxes = (1, model.config.num_queries, 4)
        assert tuple(outputs.logits.shape) == expected_logits, outputs.logits.shape
        assert tuple(outputs.pred_boxes.shape) == expected_boxes, outputs.pred_boxes.shape
        assert torch.isfinite(outputs.logits).all(), "Reference logits contain non-finite values"
        assert torch.isfinite(outputs.pred_boxes).all(), "Reference boxes contain non-finite values"
        assert (outputs.pred_boxes[..., 2:] >= 0).all(), "Reference box extents must be nonnegative"
        (result,) = processor.post_process_object_detection(
            outputs,
            threshold=SCORE_THRESHOLD,
            target_sizes=[(image.height, image.width)],
            top_k=TOP_K,
        )
    detections = [
        {"score": float(score), "class_id": int(label), "box": [float(v) for v in box]}
        for score, label, box in zip(
            result["scores"].tolist(),
            result["labels"].tolist(),
            result["boxes"].tolist(),
            strict=True,
        )
    ]
    return detections, model.config.id2label
