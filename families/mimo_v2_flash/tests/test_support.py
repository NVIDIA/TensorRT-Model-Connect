# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiMo V2 Flash identity and explicit build-profile rejection."""

from dataclasses import replace
import json
import pytest
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, load_model_metadata, resolve_family
from families.mimo_v2_flash.support import describe


def test_published_checkpoint_resolves(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(dict(model_type="mimo_v2_flash", architectures=["MiMoV2FlashForCausalLM"]))
    )
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "mimo_v2_flash"
    assert support.default_task == "text_generation"
    assert support.default_precision == "bf16"


def test_other_moe_models_are_not_claimed():
    for name in ("llada", "deepseek_v2", "qwen3_moe"):
        assert describe(ModelMetadata(dict(model_type=name), {})) is None


def test_fp8_key_scales_restart_at_each_head():
    import numpy as np
    from families.mimo_v2_flash.graph import fp8_scale_row_indices

    expected = np.repeat(np.arange(8), [128, 64] * 4)
    np.testing.assert_array_equal(fp8_scale_row_indices(768, 8, 192), expected)
    np.testing.assert_array_equal(fp8_scale_row_indices(768, 6, 192), np.arange(768) // 128)
    with pytest.raises(ValueError, match="invalid block FP8 parameter shape"):
        fp8_scale_row_indices(768, 8)


def test_checkpoint_transport_preserves_fp8_bf16_and_fp32(tmp_path):
    import ml_dtypes
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from families.mimo_v2_flash.model import weights_for

    weights = {
        "model.fp8": torch.linspace(-448, 448, 256).to(torch.float8_e4m3fn),
        "model.bf16": torch.linspace(-2, 2, 256).bfloat16(),
        "model.scale": torch.linspace(0.001, 0.1, 256),
        "other.tensor": torch.ones(1),
    }
    save_file(weights, str(tmp_path / "weights.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map={name: "weights.safetensors" for name in weights}))
    )
    actual = weights_for(tmp_path, ("model.",))
    assert set(actual) == set(weights) - {"other.tensor"}
    assert actual["model.fp8"].dtype == ml_dtypes.float8_e4m3fn
    assert actual["model.bf16"].dtype == ml_dtypes.bfloat16
    assert actual["model.scale"].dtype == np.float32
    for name, value in actual.items():
        np.testing.assert_array_equal(
            value.view(np.uint8).reshape(-1), weights[name].view(torch.uint8).numpy().reshape(-1)
        )


def test_unsupported_builds_fail_before_reading_assets(tmp_path):
    from families.mimo_v2_flash.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "mimo.bundle", "mimo_v2_flash", "text_generation", "bf16"
    )
    cases = [
        dict(dynamic_kv_cache=True),
        dict(task="encoding"),
        dict(precision="fp32"),
        dict(backend="trt_rtx"),
        dict(max_batch_size=2),
        dict(tensor_parallel_size=2),
        dict(context_parallel_size=2),
        dict(quantization="fp8"),
        dict(fp32_layers=(0,)),
        dict(mtp_seq_len=2),
        dict(max_sequence_length=320),
        dict(image_height=64),
        dict(image_width=64),
        dict(video_num_frames=1),
    ]
    for change in cases:
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **change), None)
