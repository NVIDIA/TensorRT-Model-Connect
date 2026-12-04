# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DLRMv3's FP64-accumulating NumPy reference for ``rank_structured``
(``structured_ranking``), matching families/hstu/reference.py."""

from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np

MODEL_DIRECTORY = Path(sys.prefix) / "trtmc-reference" / "dlrmv3"
DTYPES = {"float32": "<f4", "int32": "<i4", "int64": "<i8"}


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
        from families.hstu.checkpoint import load_weights
        from families.hstu.config import Config
        from families.hstu.reference import Reference

        self.spec, self.host = spec, host
        self.config = Config.load(MODEL_DIRECTORY)
        self.reference = Reference(self.config, load_weights(MODEL_DIRECTORY, self.config))

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        inputs = {}
        for item in self.host.required(request, "features"):
            dtype = DTYPES[str(item["type"])]
            shape = tuple(int(dim) for dim in item["shape"])
            raw = self.host.load_bytes(str(item["values_path"]))
            inputs[str(item["name"])] = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        result, model_ms = self.host.timed(lambda: self.reference.score(inputs)["scores"])
        arr_out = result.astype(np.float32)
        return self.host.invocation(self.host.deferred_values({
            "ranked_batches": 1,
            "shape": [int(dim) for dim in arr_out.shape],
        }, {"values": arr_out}), model_ms)
