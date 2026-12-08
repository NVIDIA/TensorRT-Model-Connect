# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the ControlNet sidecar of the official Transfer2.5 checkpoint."""

import json
from pathlib import Path


MODEL_ID = "nvidia/Cosmos-Transfer2.5-2B"
EDGE_CONTROLNET_REVISION = "8af466a4bbd893916cb24c7b232f2d83034fb6f4"


def resolve_edge_controlnet() -> Path:
    """Locate the pinned Edge ControlNet in the Hugging Face cache."""
    from huggingface_hub import hf_hub_download

    options = {
        "repo_id": MODEL_ID,
        "revision": EDGE_CONTROLNET_REVISION,
        "local_files_only": True,
    }
    config_path = Path(hf_hub_download(filename="config.json", **options))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("_class_name") != "CosmosControlNetModel":
        raise ValueError(f"Expected a CosmosControlNetModel configuration in {config_path}")
    return Path(hf_hub_download(filename="diffusion_pytorch_model.safetensors", **options))
