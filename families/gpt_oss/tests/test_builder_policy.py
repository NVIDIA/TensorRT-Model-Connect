# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path


def test_builders_bound_workspace_to_exclude_oversized_tactics() -> None:
    family = Path(__file__).resolve().parents[1]

    for name in ("model.py", "tp_builder.py"):
        source = (family / name).read_text(encoding="utf-8")
        assert "set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)" in source


def test_rank_engines_are_declared_single_profile(tmp_path, monkeypatch):
    import json
    from unittest.mock import Mock

    import pytest

    pytest.importorskip("tensorrt")
    from tensorrt_model_connect import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter
    from families.gpt_oss import model

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt_oss", "vocab_size": 32,
                                                       "hidden_size": 16, "num_attention_heads": 4,
                                                       "num_key_value_heads": 4, "num_hidden_layers": 1}))
    monkeypatch.setattr(model._GptOssModel, "load_weights", lambda *args, **kwargs: {})

    def rank_engine(*args, parallel_config, **kwargs):
        return bytes([parallel_config.rank])

    monkeypatch.setattr(model._GptOssModel, "build_engine", rank_engine)
    writer = Mock(spec=BundleWriter)
    model.build(BuildRequest(model_dir=tmp_path, output_path=tmp_path / "ranks.bundle",
                             family="gpt_oss", task="text_continuation", precision="fp32",
                             tensor_parallel_size=4), writer)
    assert [call.args for call in writer.add_bytes.call_args_list] == [
        (f"engine.rank{rank}.plan", bytes([rank])) for rank in range(4)
    ]
    name, runtime = writer.add_json.call_args.args
    assert name == "runtime.json"
    assert runtime["tensor_parallel_size"] == 4 and runtime["decoder_engine_layout"] == "single"
