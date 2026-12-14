# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.persimmon.config import PersimmonConfig


def test_layout_has_head_interleaved_qkv_and_untied_embedding():
    from families.persimmon.checkpoint import expected_shapes

    shapes = expected_shapes(PersimmonConfig.from_json({}))
    assert len(shapes) == 580
    assert shapes["model.layers.0.self_attn.query_key_value.weight"] == (12288, 4096)
    assert shapes["model.layers.35.self_attn.q_layernorm.weight"] == (64,)
    assert shapes["model.embed_tokens.weight"] == shapes["lm_head.weight"] == (262144, 4096)


@pytest.mark.parametrize(
    "name", ["../pytorch_model-00001-of-00001.bin", "pytorch_model-00000-of-00001.bin"]
)
def test_does_not_accept_noncanonical_shard_paths(tmp_path, name):
    from families.persimmon.checkpoint import read_index

    path = tmp_path / "pytorch_model.bin.index.json"
    path.write_text(json.dumps({"weight_map": {"model.embed_tokens.weight": name}}))
    with pytest.raises(ValueError, match="shard"):
        read_index(path, {"model.embed_tokens.weight": (4, 4)})


def test_weights_require_pytorch_26_for_the_restricted_loader(tmp_path, monkeypatch):
    import torch

    from families.persimmon.checkpoint import PersimmonWeights

    monkeypatch.setattr(torch, "__version__", "2.5.1")
    with pytest.raises(RuntimeError, match=r"PyTorch 2\.6"):
        PersimmonWeights(tmp_path, PersimmonConfig.from_json({}))
