# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.autoformer.model import PROFILE, expected_weight_shapes, load_checkpoint


def test_loader_rejects_truncated_category_table(tmp_path):
    torch = pytest.importorskip("torch", minversion="2.6")
    pytest.importorskip("transformers")
    shapes = expected_weight_shapes(PROFILE)
    weights = {name: torch.zeros(shape) for name, shape in shapes.items()}
    path = tmp_path / "pytorch_model.bin"
    torch.save(weights, path)
    assert set(load_checkpoint(tmp_path)) == set(shapes)

    name = "model.embedder.embedders.0.weight"
    weights[name] = weights[name][:-1]
    torch.save(weights, path)
    with pytest.raises(ValueError, match=r"embedder.*expected shape \(366, 2\)"):
        load_checkpoint(tmp_path)
