# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from families.arcee.weights import load_weights


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_weight_loader_preserves_or_rejects_checkpoint_bits(tmp_path: Path, dtype: str):
    import torch
    from safetensors.torch import save_file

    tensor = torch.tensor([[3.0, -1.0]], dtype=getattr(torch, dtype))
    save_file({"weight": tensor}, tmp_path / "model.safetensors")
    if dtype == "float32":
        with pytest.raises(ValueError, match="must be BF16"):
            load_weights(tmp_path, {"weight": (1, 2)})
    else:
        with pytest.raises(ValueError, match="shape"):
            load_weights(tmp_path, {"weight": (2, 1)})
        raw = load_weights(tmp_path, {"weight": (1, 2)})
        assert raw["weight"].tolist() == tensor.view(torch.uint16).tolist()


def test_weight_loader_rejects_shard_path_escape(tmp_path: Path):
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map":{"weight":"../model.safetensors"}}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="shard filename"):
        load_weights(tmp_path, {"weight": (1, 2)})
