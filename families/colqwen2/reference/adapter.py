# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent FP32 ColQwen2 query and document vectors for paired qualification."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import ColQwen2ForRetrieval, ColQwen2Processor

        self.host, self.spec = host, spec
        self.processor = ColQwen2Processor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            ColQwen2ForRetrieval.from_pretrained(spec.model, attn_implementation="eager", **spec.model_kwargs()).to(spec.device).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        if ("query" in request) == ("image_path" in request):
            raise ValueError("ColQwen2 requires one query or one document")
        if "query" in request:
            inputs = self.processor(text=[request["query"]], return_tensors="pt")
        else:
            image = self.host.load_image(str(self.host.required(request, "image_path")))
            if image.size != (224, 224):
                raise ValueError("ColQwen2 reference requires the same 224x224 document")
            inputs = self.processor(images=[image], return_tensors="pt")
        inputs = {
            name: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point() else value.to(self.spec.device)
            for name, value in inputs.items()
        }
        encoded, model_ms = self.host.timed(lambda: self.model(**inputs, use_cache=False))
        vectors = encoded.embeddings[0].detach().float().cpu().numpy()
        rows, width = vectors.shape
        observation = self.host.deferred_values({"num_vectors": int(rows), "dim": int(width)},
                                                {"data": vectors.reshape(-1)})
        return self.host.invocation(observation, model_ms)
