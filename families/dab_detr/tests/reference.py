# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline Hugging Face reference for the original checkpoint layout."""

import json


def reference_detections(model_dir, image, device):
    import torch
    from safetensors import safe_open
    from transformers import (
        DabDetrConfig,
        DabDetrForObjectDetection,
        ConditionalDetrImageProcessor,
        TimmBackboneConfig,
    )

    raw_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    # The original config predates backbone_config. Explicit timm construction
    # prevents Transformers from looking up the bare timm name on the Hub.
    backbone_name = raw_config.pop("backbone")
    backbone_options = raw_config.pop("backbone_kwargs", {})
    raw_config.pop("use_timm_backbone")
    raw_config.pop("use_pretrained_backbone", None)
    raw_config["backbone_config"] = TimmBackboneConfig(
        backbone=backbone_name,
        num_channels=backbone_options.get("in_chans", 3),
        out_indices=backbone_options.get("out_indices", [1, 2, 3, 4]),
    )
    model, loading = DabDetrForObjectDetection.from_pretrained(
        model_dir,
        config=DabDetrConfig(**raw_config),
        local_files_only=True,
        attn_implementation="eager",
        output_loading_info=True,
        # The original archive uses the alias of the tied box head. Load the
        # six tensors under the canonical names before Transformers ties them.
        key_mapping={r"^model\.decoder\.bbox_embed\.": "bbox_predictor."},
    )
    assert not any(
        loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
    )
    # Transformers 5.2 can report an empty missing-key set even when this
    # aliased head was overwritten, so verify its actual parameters.
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as archive:
        for name, tensor in model.bbox_predictor.state_dict().items():
            key = f"model.decoder.bbox_embed.{name}"
            assert torch.equal(tensor, archive.get_tensor(key)), f"Incorrect reference weight {key}"
    model = model.to(device=device, dtype=torch.float32).eval()
    processor = ConditionalDetrImageProcessor.from_pretrained(model_dir, local_files_only=True)
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
        (result,) = processor.post_process_object_detection(
            outputs, threshold=0.4, target_sizes=[(image.height, image.width)]
        )
    detections = [
        {"score": score, "class_id": label, "box": box}
        for score, label, box in zip(
            result["scores"].tolist(),
            result["labels"].tolist(),
            result["boxes"].tolist(),
            strict=True,
        )
    ]
    return detections, model.config.id2label
