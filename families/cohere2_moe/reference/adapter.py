# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""North Mini Code (Cohere2 MoE) standalone PyTorch reference adapter for ``generate``."""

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
        from transformers import AutoTokenizer

        from families.cohere2_moe.tests.reference import NorthReference

        self.spec, self.host = spec, host
        pretrained = spec.pretrained_kwargs()
        model_dir = _resolve_model_dir(spec.model, pretrained)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.ref = NorthReference(model_dir, spec.device)
        self.vocab_size = int(self.ref.cfg.get("vocab_size", self.ref.embedding.shape[0]))

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        prompt_ids = list(self.tokenizer.encode(prompt, add_special_tokens=True))
        limit = int(request.get("max_new_tokens", 16))
        ids, model_ms = self.host.timed(lambda: self.ref.generate(prompt_ids, limit, self.vocab_size))
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
