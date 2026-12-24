# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kolors ChatGLM ``text_encoder`` token-feature reference for ``encode`` (``text_to_token_features``)."""

import json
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
        from diffusers.pipelines.kolors.text_encoder import ChatGLMConfig, ChatGLMModel
        from safetensors import safe_open

        self.spec, self.host = spec, host
        model_dir = _resolve_model_dir(spec.model, spec.pretrained_kwargs())
        component = model_dir / "text_encoder"
        cfg = ChatGLMConfig.from_pretrained(str(component))
        raw = ChatGLMModel(cfg, empty_init=True)
        index = json.loads((component / "model.safetensors.index.fp16.json").read_text(encoding="utf-8"))["weight_map"]
        state = {}
        for shard in sorted(set(index.values())):
            with safe_open(str(component / shard), framework="pt", device="cpu") as stream:
                for name, owner in index.items():
                    if owner == shard:
                        state[name] = stream.get_tensor(name).to(spec.dtype)
        raw.load_state_dict(state, strict=True)
        raw = raw.to(device=spec.device, dtype=spec.dtype).eval()
        self.model = host.maybe_compile(raw, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        raw_ids = [int(t) for t in self.host.required(request, "token_ids")]
        if not raw_ids:
            raise self.host.Error("kolors requires non-empty token_ids")
        input_ids = torch.tensor([raw_ids], dtype=torch.long, device=self.spec.device)
        mask = torch.ones_like(input_ids)
        output, model_ms = self.host.timed(
            lambda: self.model(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state[:, 0, :]
        )
        observation = self.host.tensor_observation(output, artifact_base)
        observation.update(dim=int(output.shape[-1]), values=output.float().flatten().tolist(), feature_kind="token")
        return self.host.invocation(observation, model_ms)
