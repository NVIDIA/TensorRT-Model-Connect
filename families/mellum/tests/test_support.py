# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_mellum_checkpoint_has_one_owner():
    family, support = resolve_family(ModelMetadata({"model_type": "mellum"}, {}))
    assert family == "mellum"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"


def test_oversized_profile_is_rejected_before_engine_construction(tmp_path):
    import json
    from types import SimpleNamespace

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
    request = SimpleNamespace(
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
        max_sequence_length=1025,
    )
    with pytest.raises(ValueError, match="fixed KV profile"):
        build(request, None)
