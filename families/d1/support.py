# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""d1 checkpoints carry LFM2-VL weights and the release's own decision code, which names its
model class in ``auto_map``. Ordinary LFM2-VL checkpoints are not claimed."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata

RELEASE_FILES = frozenset(
    {"modeling_d1.py", "runner.py", "prompt.py", "api.py", "hybrid.py", "lfm2_vl.py"}
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    auto_map = metadata.config.get("auto_map")
    if (
        metadata.model_type == "lfm2_vl"
        and isinstance(auto_map, dict)
        and auto_map.get("AutoModel") == "modeling_d1.D1Model"
        and RELEASE_FILES <= set(metadata.files)
    ):
        return FamilySupport(("structured_decision",), "structured_decision", "bf16")
    return None
