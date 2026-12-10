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
        count = request.get("batch_size", 1)
        if type(count) is not int or count != 1:
            raise self.host.Error("ColQwen2 retrieval accepts one query or document")
        config = request.get("config", {})
        if not isinstance(config, Mapping) or config:
            raise self.host.Error("ColQwen2 retrieval accepts an empty config object")
        input_keys = request.keys() - {"batch_size", "config"}
        if input_keys == {"query"}:
            query = request["query"]
            if not isinstance(query, str) or not query or "<|image_pad|>" in query:
                raise self.host.Error("ColQwen2 requires nonempty query text without image placeholders")
            try:
                size = len(query.encode("utf-8"))
            except UnicodeEncodeError as exc:
                raise self.host.Error("ColQwen2 query must be valid UTF-8") from exc
            if size > 16 * 1024:
                raise self.host.Error("ColQwen2 query exceeds 16 KiB")
            inputs = self.processor(text=[query], return_tensors="pt")
            if not 0 < inputs["input_ids"].shape[1] <= 128:
                raise self.host.Error("ColQwen2 prepared query exceeds its 128-token profile")
        elif input_keys == {"image_path"}:
            path = request["image_path"]
            if not isinstance(path, str) or not path:
                raise self.host.Error("ColQwen2 document must have an image path")
            image = self.host.load_image(path)
            if image.size != (224, 224):
                raise self.host.Error("ColQwen2 reference requires the same 224x224 document")
            inputs = self.processor(images=[image], return_tensors="pt")
        else:
            raise self.host.Error("ColQwen2 requires exactly one query or one document")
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
