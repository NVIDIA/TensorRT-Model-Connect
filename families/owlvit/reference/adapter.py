# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OWL-ViT's Transformers model for ``detect_prompted``, as tests/test_e2e.py runs it: one query per
'.'-separated phrase of the prompt, grounded post-processing at the request's score threshold, and boxes
mapped directly to original image height and width (OWL-ViT stretches each axis rather than padding)."""

from pathlib import Path
from typing import Any, Mapping

_UNICODE_WHITESPACE = (
    "\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007"
    "\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)


def _phrases(prompt: str) -> list[str]:
    return [phrase.strip(" \t\n\r") for phrase in prompt.split(".") if phrase.strip(_UNICODE_WHITESPACE)]


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoProcessor, OwlViTForObjectDetection

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(OwlViTForObjectDetection.from_pretrained(
            spec.model, **spec.model_kwargs()).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path")))
        phrases = _phrases(str(self.host.required(request, "prompt")))
        encoding = self.processor(images=image, text=[phrases], return_tensors="pt")
        batch = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                 else value.to(self.spec.device) for key, value in encoding.items()}
        outputs, model_ms = self.host.timed(lambda: self.model(**batch))
        result = self.processor.post_process_grounded_object_detection(
            outputs=outputs, threshold=float(request.get("score_threshold", 0.1)),
            target_sizes=torch.tensor([[image.height, image.width]]))[0]
        boxes = result["boxes"].float().cpu()
        return self.host.invocation({
            "detected_images": 1, "detections": int(boxes.shape[0]), "boxes": boxes.flatten().tolist(),
            "scores": result["scores"].float().cpu().tolist(),
            "labels": [phrases[int(label)] for label in result["labels"].cpu().tolist()],
            "coordinates": "xyxy", "units": "pixels", "image_width": image.width, "image_height": image.height,
        }, model_ms)
