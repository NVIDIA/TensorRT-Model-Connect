# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import json
from pathlib import Path
import pytest
from tensorrt_model_connect import BuildRequest
from families.minimax_m3.model import _validate_config, build


@pytest.fixture
def config():
    return json.loads((Path(__file__).parent / "fixtures/config.json").read_text())


def request(tmp_path):
    return BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="minimax_m3",
        task="text_continuation",
        precision="bf16",
        max_sequence_length=128,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("task", "chat"),
        ("backend", "trt_rtx"),
        ("precision", "fp16"),
        ("precision", "fp32"),
        ("max_batch_size", 2),
        ("tensor_parallel_size", 2),
        ("context_parallel_size", 2),
        ("dynamic_kv_cache", True),
        ("quantization", "nvfp4"),
        ("fp32_layers", (1,)),
        ("mtp_seq_len", 2),
        ("image_height", 672),
        ("image_width", 672),
        ("video_num_frames", 2),
        ("max_sequence_length", 1),
        ("max_sequence_length", 129),
    ],
)
def test_unsupported_requests_rejected(tmp_path, config, field, value):
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request(tmp_path), **{field: value}), None)


def test_published_short_context_profile(tmp_path, config):
    _validate_config(config)


@pytest.mark.parametrize("mutation", ["index_values", "local_block", "layers", "quantization"])
def test_incompatible_mathematical_contract_rejected(tmp_path, config, mutation):
    if mutation == "index_values":
        config["text_config"]["sparse_attention_config"]["sparse_disable_index_value"][0] = 0
    elif mutation == "local_block":
        config["text_config"]["sparse_attention_config"]["sparse_local_block"] = 0
    elif mutation == "layers":
        config["text_config"]["num_hidden_layers"] = 1
    else:
        config["quantization_config"]["moe_quant_algo"] = "INT4"
    with pytest.raises(ValueError):
        _validate_config(config)
