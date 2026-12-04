# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BEVFusion's upstream PyTorch BEV decoder reference for ``spatial_scores``
(``spatial_features_to_class_scores``), matching families/bevfusion/tests/reference.py."""

from pathlib import Path
import sys
from typing import Any, Mapping

MODEL_DIRECTORY = Path(sys.prefix) / "trtmc-reference" / "bevfusion-bev"


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from families.bevfusion.tests.reference import Reference

        self.spec, self.host = spec, host
        self.model = Reference(
            MODEL_DIRECTORY / "reference", MODEL_DIRECTORY / "bevfusion-seg.pth"
        ).to(spec.device, spec.dtype).eval()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import numpy as np
        import torch

        specs = {item["name"]: item for item in self.host.required(request, "feature_maps")}
        tensors = {}
        for name in ("camera_bev", "lidar_bev"):
            item = specs[name]
            shape = (1, int(item["channels"]), int(item["height"]), int(item["width"]))
            raw = self.host.load_bytes(str(item["values_path"]))
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            tensors[name] = torch.from_numpy(arr).to(self.spec.device, self.spec.dtype)
        scores, model_ms = self.host.timed(
            lambda: self.model(tensors["camera_bev"], tensors["lidar_bev"])[0].float()
        )
        arr_out = scores.cpu().numpy()
        return self.host.invocation(self.host.deferred_values({
            "scored_maps": 1,
            "shape": list(arr_out.shape),
        }, {"values": arr_out}), model_ms)
