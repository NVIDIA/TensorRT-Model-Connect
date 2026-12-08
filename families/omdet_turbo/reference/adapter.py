# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OmDet-Turbo's Transformers model for ``detect_prompted``, as tests/test_e2e.py runs it:
constructs TimmBackbone with the checkpoint's backbone_kwargs to avoid Hub probes in offline mode,
splits comma-separated class labels, builds ``Detect <classes>.`` as the task prompt, and applies
grounded post-processing with the request's score and NMS thresholds."""

import json
from pathlib import Path
from typing import Any, Mapping


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from safetensors.torch import load_file
        from transformers import (
            AutoProcessor,
            OmDetTurboConfig,
            OmDetTurboForObjectDetection,
            TimmBackboneConfig,
        )
        from transformers.models.timm_backbone.modeling_timm_backbone import TimmBackbone

        self.spec, self.host = spec, host
        checkpoint = _checkpoint_dir(spec)
        raw_cfg = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        backbone_name = raw_cfg.pop("backbone", "swin_tiny_patch4_window7_224")
        backbone_kwargs = dict(raw_cfg.pop("backbone_kwargs", None) or {})
        out_indices = backbone_kwargs.pop("out_indices", raw_cfg.get("backbone_out_indices", [1, 2, 3]))
        raw_cfg["backbone_config"] = TimmBackboneConfig(backbone=backbone_name, out_indices=out_indices)
        config = OmDetTurboConfig(**raw_cfg)

        model = OmDetTurboForObjectDetection(config)
        model.vision_backbone.vision_backbone = TimmBackbone(config.backbone_config, **backbone_kwargs)
        model.load_state_dict(load_file(str(checkpoint / "model.safetensors")), strict=True)
        self.model = host.maybe_compile(model.to(spec.device, spec.dtype).eval(), spec)
        self.processor = AutoProcessor.from_pretrained(
            str(checkpoint), **spec.pretrained_kwargs(), use_fast=False)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        classes = [item.strip() for item in str(self.host.required(request, "prompt")).split(",") if item.strip()]
        task = f"Detect {', '.join(classes)}."
        encoding = self.processor(images=image, text=[classes], task=[task], return_tensors="pt")
        batch = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                 else value.to(self.spec.device) for key, value in encoding.items()}
        outputs, model_ms = self.host.timed(lambda: self.model(**batch))
        result = self.processor.post_process_grounded_object_detection(
            outputs, text_labels=[classes],
            threshold=float(request.get("score_threshold", 0.3)),
            nms_threshold=float(request.get("nms_threshold", 0.5)),
            target_sizes=[(image.height, image.width)])[0]
        boxes = result["boxes"].float().cpu()
        return self.host.invocation({
            "detected_images": 1, "detections": int(boxes.shape[0]), "boxes": boxes.flatten().tolist(),
            "scores": result["scores"].float().cpu().tolist(),
            "labels": [str(label) for label in result["text_labels"]],
            "coordinates": "xyxy", "units": "pixels", "image_width": image.width, "image_height": image.height,
        }, model_ms)
