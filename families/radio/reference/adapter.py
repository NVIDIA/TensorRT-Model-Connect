# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""C-RADIO vision feature reference for ``extract_features`` (``image_to_token_and_pooled_features``)."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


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
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        self.spec, self.host = spec, host
        pretrained = spec.pretrained_kwargs()
        model_dir = _resolve_model_dir(spec.model, pretrained)
        config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
        cls = get_class_from_dynamic_module(config.auto_map["AutoModel"], str(model_dir), local_files_only=True)
        raw = cls(config)
        raw.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True)
        raw = raw.to(device=spec.device, dtype=spec.dtype).eval()
        self.model = host.maybe_compile(raw, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path")))
        pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0).to(
            device=self.spec.device, dtype=self.spec.dtype
        )
        (summary, patches), model_ms = self.host.timed(lambda: self.model(tensor))
        hidden = patches.detach().float().cpu().numpy()
        pooled = summary.detach().float().cpu().numpy()
        observation = {
            "processed_images": 1,
            "feature_elements": int(hidden.size + pooled.size),
            "last_hidden_state_shape": list(hidden.shape),
            "pooler_output_shape": list(pooled.shape),
        }
        return self.host.invocation(
            self.host.deferred_values(observation, {"last_hidden_state": hidden, "pooler_output": pooled}),
            model_ms,
        )
