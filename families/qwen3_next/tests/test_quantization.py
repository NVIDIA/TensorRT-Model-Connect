# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 checkpoint reuse contracts."""

import json

import numpy as np
import pytest

from families.qwen3_next import quantization as q


def test_e4m3_table_matches_the_format():
    values = q.e4m3_values()
    assert values[0x38] == 1.0
    assert values[0x7E] == 448.0
    assert values[0xFE] == -448.0
    assert values[0x01] == 2.0**-9
    assert values[0x08] == 2.0**-6
    assert np.signbit(values[0x80]) and values[0x80] == 0
    assert np.isnan(values[0x7F]) and np.isnan(values[0xFF])
    finite = values[:127]
    assert np.all(np.diff(finite) > 0)


PUBLISHED_FP8 = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
    "modules_to_not_convert": ["lm_head"],
}


def test_checkpoint_format_detection():
    assert q.checkpoint_quantization({}) is None
    assert q.checkpoint_quantization({"quantization_config": PUBLISHED_FP8}) == "fp8"
    for field, value in (
        ("quant_method", "modelopt"),
        ("weight_block_size", [1, 128]),
        ("activation_scheme", "static"),
    ):
        with pytest.raises(ValueError, match=field):
            q.checkpoint_quantization({"quantization_config": {**PUBLISHED_FP8, field: value}})


def test_requested_quantization_must_match_the_checkpoint():
    assert q.resolve_quantization(None, None) is None
    assert q.resolve_quantization("none", None) is None
    assert q.resolve_quantization("fp8", "fp8") == "fp8"
    with pytest.raises(ValueError, match="stores FP8 weights"):
        q.resolve_quantization("none", "fp8")
    with pytest.raises(ValueError, match="requires the published"):
        q.resolve_quantization("fp8", None)
    for unsupported in ("nvfp4", "int4"):
        with pytest.raises(ValueError, match=unsupported):
            q.resolve_quantization(unsupported, None)


def test_fp8_blocks_use_the_inverse_scale_per_128_block():
    codes = np.full((256, 384), 0x38, np.uint8)  # every code is 1.0
    scale = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    values = q.dequantize_fp8(codes, scale)
    assert values.shape == (256, 384)
    assert values[0, 0] == 1 and values[127, 127] == 1 and values[0, 128] == 2
    assert values[128, 0] == 4 and values[255, 383] == 6
    with pytest.raises(ValueError, match="scale shape"):
        q.dequantize_fp8(codes, scale.T)
    with pytest.raises(ValueError, match="128x128"):
        q.fp8_scale_blocks(np.ones((1, 1)), (100, 128))
    with pytest.raises(ValueError, match="finite and positive"):
        q.fp8_scale_blocks(np.zeros((2, 3)), (256, 384))
    q.check_fp8_codes(codes, "w")
    codes[3, 4] = 0xFF
    with pytest.raises(ValueError, match="NaN codes"):
        q.check_fp8_codes(codes, "w")


def test_cli_quantization_choices_match_the_builder():
    from pathlib import Path

    spec = json.loads((Path(q.__file__).parent / "cli.json").read_text())
    (argument,) = [a for a in spec["commands"][0]["arguments"] if a["name"] == "quantization"]
    assert argument["choices"] == ["none", *q.QUANTIZATIONS]
    assert argument["default"] == "none"
