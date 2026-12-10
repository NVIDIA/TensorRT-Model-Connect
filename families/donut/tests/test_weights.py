# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.donut.model import _Graph


def test_rejects_new_unmapped_tensors():
    graph = _Graph(None, None, {
        "position": np.zeros((2, 2), dtype=np.int64),
        "classifier": np.ones(2, dtype=np.float32),
        "final_layernorm": np.ones(2, dtype=np.float32),
    })
    graph.weight("position", (2, 2), dtype=np.int64)
    graph.weight("classifier", (2,))
    with pytest.raises(ValueError, match="final_layernorm"):
        graph.validate_complete()
