# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OneFormer's Transformers model for ``segment`` (``image_to_semantic_segmentation``),
as tests/test_e2e.py runs it: rebuilds the processor's class metadata locally from the
checkpoint's ``preprocessor_config.json`` (avoiding a second Hub fetch offline), runs
OneFormerForUniversalSegmentation with ``task_inputs=["semantic"]``, and post-processes
to the original image size."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any, Mapping


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoTokenizer, OneFormerForUniversalSegmentation, OneFormerProcessor
        from transformers.models.oneformer.image_processing_oneformer_fast import (
            OneFormerImageProcessorFast,
        )

        self.spec, self.host = spec, host
        checkpoint = _checkpoint_dir(spec)
        metadata = json.loads(
            (checkpoint / "preprocessor_config.json").read_text(encoding="utf-8")
        )["metadata"]
        class_info = {
            str(index): {"name": name, "isthing": index in metadata["thing_ids"]}
            for index, name in enumerate(metadata["class_names"])
        }
        self._tmpdir = tempfile.TemporaryDirectory(prefix="trtmc-oneformer-")
        info_path = Path(self._tmpdir.name) / "class_info.json"
        info_path.write_text(json.dumps(class_info), encoding="utf-8")
        image_processor = OneFormerImageProcessorFast.from_pretrained(
            str(checkpoint), repo_path=None, class_info_file=str(info_path), **spec.pretrained_kwargs()
        )
        self.processor = OneFormerProcessor(
            image_processor=image_processor,
            tokenizer=AutoTokenizer.from_pretrained(str(checkpoint), **spec.pretrained_kwargs()),
        )
        self.model = host.maybe_compile(OneFormerForUniversalSegmentation.from_pretrained(
            str(checkpoint), **spec.model_kwargs()).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(images=image, task_inputs=["semantic"], return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.spec.device, self.spec.dtype)
        task_inputs = inputs["task_inputs"].to(self.spec.device)
        outputs, model_ms = self.host.timed(
            lambda: self.model(pixel_values=pixels, task_inputs=task_inputs))
        cpu_outputs = SimpleNamespace(
            class_queries_logits=outputs.class_queries_logits.float().cpu(),
            masks_queries_logits=outputs.masks_queries_logits.float().cpu(),
        )
        mask = self.processor.post_process_semantic_segmentation(
            cpu_outputs, target_sizes=[(image.height, image.width)])[0].cpu().numpy()
        return self.host.invocation(self.host.deferred_values({
            "segmented_images": 1, "num_masks": 1, "mask_pixels": int(mask.size),
            "height": image.height, "width": image.width,
        }, {"mask": mask}), model_ms)

    def close(self) -> None:
        self._tmpdir.cleanup()
