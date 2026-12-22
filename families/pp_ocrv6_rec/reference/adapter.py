# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PP-OCRv6 medium text recognition reference for ``generate`` (``images_text_to_text``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import PPOCRV6SmallRecForTextRecognition, PPOCRV6SmallRecImageProcessor

        self.spec, self.host = spec, host
        self.processor = PPOCRV6SmallRecImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            PPOCRV6SmallRecForTextRecognition.from_pretrained(
                spec.model, **spec.model_kwargs(), device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        if request.get("prompt"):
            raise self.host.Error("pp_ocrv6_rec does not accept a text prompt")
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {
            k: (v.to(self.spec.device, self.spec.dtype) if v.is_floating_point() else v.to(self.spec.device))
            if hasattr(v, "to")
            else v
            for k, v in inputs.items()
        }
        prediction, model_ms = self.host.timed(lambda: self.model(**inputs))
        text = self.processor.post_process_text_recognition(prediction)[0]["text"]
        raw_ids = prediction.last_hidden_state.argmax(dim=-1)[0].cpu().tolist()
        ids = [val for i, val in enumerate(raw_ids) if val != 0 and (i == 0 or val != raw_ids[i - 1])]
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
