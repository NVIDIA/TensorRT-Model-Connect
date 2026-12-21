# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uni3D-B's PyTorch point-encoder reference for ``embed_points``
(``points_to_embedding``), matching families/uni3d/tests/official_reference.py."""

from pathlib import Path
import sys
from typing import Any, Mapping

MODEL_DIRECTORY = Path(sys.prefix) / "trtmc-reference" / "uni3d-b"


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from families.uni3d.tests.official_reference import load

        self.spec, self.host = spec, host
        self.model = load(MODEL_DIRECTORY, spec.device)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import numpy as np
        import torch

        count = int(self.host.required(request, "num_points"))
        dim = int(request.get("input_dim", 6))
        raw = self.host.load_bytes(str(self.host.required(request, "points_path")))
        points = np.frombuffer(raw, dtype="<f4").reshape(count, dim).copy()
        tensor = torch.from_numpy(points)[None].to(self.spec.device)

        def _forward():
            out = self.model(tensor)[0].float()
            return out / torch.linalg.norm(out).clamp(min=1e-12)

        embedding, model_ms = self.host.timed(_forward)
        arr_out = embedding.cpu().numpy()
        return self.host.invocation(self.host.deferred_values({
            "embedded_clouds": 1,
            "dimensions": int(arr_out.size),
        }, {"values": arr_out}), model_ms)
