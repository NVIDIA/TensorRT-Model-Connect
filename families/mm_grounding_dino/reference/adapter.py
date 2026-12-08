# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MM Grounding DINO's Transformers model for ``detect_prompted``, as tests/test_e2e.py runs it:
restores the checkpoint's untied decoder heads, disables custom deformable-attention kernels, resizes
the image to the bundle's fixed square with Pillow bilinear before the processor (do_resize=False),
and returns boxes in source pixels."""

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
        from transformers import AutoProcessor, MMGroundingDinoForObjectDetection

        from families.mm_grounding_dino.reference.checkpoint import restore_decoder_heads

        self.spec, self.host = spec, host
        checkpoint = _checkpoint_dir(spec)
        self.processor = AutoProcessor.from_pretrained(str(checkpoint), **spec.pretrained_kwargs())
        model = MMGroundingDinoForObjectDetection.from_pretrained(str(checkpoint), **spec.model_kwargs())
        restore_decoder_heads(model, checkpoint)
        model.config.disable_custom_kernels = True
        self.model = host.maybe_compile(model.to(spec.device, spec.dtype).eval(), spec)
        width, height = spec.options["image_size"]  # the manifest's image_width and image_height
        self.size = (int(width), int(height))

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        from PIL import Image

        image = self.host.load_image(str(self.host.required(request, "image_path")))
        resized = image.resize(self.size, Image.Resampling.BILINEAR)
        encoding = self.processor(images=resized, text=str(self.host.required(request, "prompt")),
                                  return_tensors="pt", do_resize=False)
        batch = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                 else value.to(self.spec.device) for key, value in encoding.items()}
        outputs, model_ms = self.host.timed(lambda: self.model(**batch))
        result = self.processor.post_process_grounded_object_detection(
            outputs, batch["input_ids"], threshold=float(request.get("box_threshold", 0.3)),
            text_threshold=float(request.get("text_threshold", 0.25)),
            target_sizes=[(image.height, image.width)])[0]
        boxes = result["boxes"].float().cpu()
        return self.host.invocation({
            "detected_images": 1, "detections": int(boxes.shape[0]), "boxes": boxes.flatten().tolist(),
            "scores": result["scores"].float().cpu().tolist(),
            "labels": [str(label) for label in result["text_labels"]],
            "coordinates": "xyxy", "units": "pixels", "image_width": image.width, "image_height": image.height,
        }, model_ms)
