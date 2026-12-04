# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TIPSv2's remote-code Transformers model for ``relevance``, as tests/test_e2e.py runs it:
resizes the image to ``img_size`` into [0, 1] without ImageNet normalization, computes unit-normalized
image cls_token and text embeddings, and divides their cosine similarity by ``config.temperature``."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from torchvision import transforms
        from transformers import AutoModel

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(AutoModel.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)
        size = int(self.model.config.img_size)
        self.transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
        self.temperature = float(self.model.config.temperature)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        queries = [str(query) for query in self.host.required(request, "queries")]
        pixels = self.transform(image).unsqueeze(0).to(self.spec.device, self.spec.dtype)

        def score() -> Any:
            image_vector = self.model.encode_image(pixels).cls_token[0, 0].float()
            text_vectors = self.model.encode_text(queries).float()
            unit_image = image_vector / image_vector.norm()
            unit_texts = text_vectors / text_vectors.norm(dim=-1, keepdim=True)
            return (unit_texts @ unit_image) / self.temperature

        scores, model_ms = self.host.timed(score)
        values = scores.cpu().tolist()
        return self.host.invocation({
            "scored_pairs": len(values), "scores": values, "queries": queries,
            "top_class": max(range(len(values)), key=values.__getitem__),
        }, model_ms)
