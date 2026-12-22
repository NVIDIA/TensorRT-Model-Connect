# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kandinsky S2V ``text_encoder_2`` CLIP token-feature reference for ``encode`` (``text_to_token_features``)."""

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
        from safetensors.torch import load_file
        from transformers import CLIPTextConfig, CLIPTextModel

        self.spec, self.host = spec, host
        model_dir = _resolve_model_dir(spec.model, spec.pretrained_kwargs())
        component = model_dir / "text_encoder_2"
        cfg = CLIPTextConfig.from_pretrained(str(component))
        cfg._attn_implementation = "eager"
        raw = CLIPTextModel(cfg)
        state = load_file(str(component / "model.safetensors"), device="cpu")
        getattr(raw, "text_model", raw).load_state_dict(
            {k.removeprefix("text_model."): v for k, v in state.items()}, strict=True
        )
        raw = raw.to(device=spec.device, dtype=spec.dtype).eval()
        self.model = host.maybe_compile(raw, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        raw_ids = [int(t) for t in self.host.required(request, "token_ids")]
        if not raw_ids:
            raise self.host.Error("kandinsky_s2v requires non-empty token_ids")
        input_ids = torch.tensor([raw_ids], dtype=torch.long, device=self.spec.device)
        output, model_ms = self.host.timed(lambda: self.model(input_ids=input_ids).last_hidden_state[0])
        observation = self.host.tensor_observation(output, artifact_base)
        observation.update(dim=int(output.shape[-1]), values=output.float().flatten().tolist(), feature_kind="token")
        return self.host.invocation(observation, model_ms)
