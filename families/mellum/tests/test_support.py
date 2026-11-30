# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_mellum_checkpoint_has_one_owner():
    family, support = resolve_family(ModelMetadata({"model_type": "mellum"}, {}))
    assert family == "mellum"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"


def _request(tmp_path, length):
    from types import SimpleNamespace

    return SimpleNamespace(
        task="text_continuation",
        backend="trt",
        dynamic_kv_cache=False,
        precision="fp32",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization=None,
        fp32_layers=(),
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        model_dir=tmp_path,
        max_sequence_length=length,
    )


def test_oversized_profile_is_rejected_before_engine_construction(tmp_path):
    import json

    import pytest

    from families.mellum.model import build

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "mellum",
                "attention_bias": False,
                "hidden_act": "silu",
                "norm_topk_prob": True,
                "mlp_layer_types": ["sparse"],
                "sliding_window": 2048,
                "max_position_embeddings": 2048,
            }
        )
    )
    request = _request(tmp_path, 1025)
    with pytest.raises(ValueError, match="fixed KV profile"):
        build(request, None)


def test_rotary_tables_ignore_default_device_and_dtype():
    import numpy as np
    import torch
    from transformers import MellumConfig
    from families.mellum.model import _rope_tables

    cfg = MellumConfig(
        hidden_size=8,
        num_attention_heads=2,
        head_dim=4,
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
    ).to_dict()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            tables = _rope_tables(cfg, 4, 8)
        assert all(
            x.dtype == np.float32 and np.isfinite(x).all() for pair in tables.values() for x in pair
        )
    finally:
        torch.set_default_dtype(previous)


def test_invalid_eos_is_rejected_before_weights(tmp_path, monkeypatch):
    import json
    import pytest
    from families.mellum import model

    def forbidden(*args, **kwargs):
        raise AssertionError("Weight loading must not start for invalid EOS metadata")

    monkeypatch.setattr(model, "load_weights", forbidden)
    cfg = dict(
        model_type="mellum",
        attention_bias=False,
        hidden_act="silu",
        norm_topk_prob=True,
        mlp_layer_types=["sparse"],
        sliding_window=2048,
        max_position_embeddings=2048,
        vocab_size=100,
    )
    for eos in [[28, 29], None, True, 28.5, -1, 100]:
        (tmp_path / "config.json").write_text(json.dumps(dict(cfg, eos_token_id=eos)))
        with pytest.raises(ValueError, match="integer EOS"):
            model.build(_request(tmp_path, 128), None)
