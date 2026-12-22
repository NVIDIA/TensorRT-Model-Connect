# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SLANeXt wired table structure recognition reference for ``generate`` (``images_text_to_text``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import SLANeXtForTableRecognition, SLANeXtImageProcessor

        self.spec, self.host = spec, host
        self.processor = SLANeXtImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            SLANeXtForTableRecognition.from_pretrained(
                spec.model, **spec.model_kwargs(), device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        if request.get("prompt"):
            raise self.host.Error("SLANeXt accepts only an empty prompt")
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(images=image, return_tensors="pt")
        batch = {
            k: (v.to(self.spec.device, self.spec.dtype) if v.is_floating_point() else v.to(self.spec.device))
            if hasattr(v, "to")
            else v
            for k, v in inputs.items()
        }
        output, model_ms = self.host.timed(lambda: self.model(**batch))
        decoded = self.processor.post_process_table_recognition(output)
        ids = output.last_hidden_state[0].argmax(dim=-1).cpu().tolist()
        text = "".join(decoded["structure"])
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
