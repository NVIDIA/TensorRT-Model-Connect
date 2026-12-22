# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax M3 standalone PyTorch reference adapter for ``generate``."""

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

        from families.minimax_m3.tests.reference import Reference

        self.spec, self.host = spec, host
        pretrained = spec.pretrained_kwargs()
        model_dir = _resolve_model_dir(spec.model, pretrained)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
        self.ref = Reference(model_dir, precision=spec.precision)
        self.eos_id = getattr(self.tokenizer, "eos_token_id", None)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        prompt = str(self.host.required(request, "prompt"))
        prompt_ids = list(self.tokenizer.encode(prompt, add_special_tokens=True))
        limit = int(request.get("max_new_tokens", 16))

        def _gen() -> list[int]:
            tokens = list(prompt_ids)
            generated: list[int] = []
            with torch.inference_mode():
                for _ in range(limit):
                    scores = self.ref.logits(tokens)[-1]
                    next_id = int(scores.argmax().item())
                    generated.append(next_id)
                    if self.eos_id is not None and next_id == self.eos_id:
                        break
                    tokens.append(next_id)
            return generated

        ids, model_ms = self.host.timed(_gen)
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
