# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ERNIE 4.5 VL MoE reference adapter wrapping ``families/ernie4_5_vl_moe/tests/reference.py``."""

from pathlib import Path
from typing import Any, Mapping


def _resolve_model_dir(model_source: str, kwargs: Mapping[str, Any]) -> Path:
    path = Path(model_source)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=model_source,
            revision=kwargs.get("revision"),
            local_files_only=bool(kwargs.get("local_files_only", False)),
        )
    )


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from families.ernie4_5_vl_moe.tests.reference import generate, load_model

        self.spec, self.host = spec, host
        self._generate = generate
        self.model_dir = _resolve_model_dir(spec.model, spec.pretrained_kwargs())
        self.model = load_model(self.model_dir, spec.device)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path"))).convert("RGB")
        prompt = str(self.host.required(request, "prompt"))
        limit = int(request.get("max_new_tokens", 64))
        result, model_ms = self.host.timed(
            lambda: self._generate(
                self.model_dir,
                [image],
                prompt,
                video=False,
                tokens=limit,
                model=self.model,
            )
        )
        ids = list(result["reference_ids"])
        return self.host.invocation(
            {"text": str(result["reference_text"]), "token_ids": ids, "output_tokens": len(ids)},
            model_ms,
        )
