# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import Mock

import pytest

from families.slanext.config import PROCESSOR, VISION, check_config
from families.slanext.model import checkpoint_shapes, validate_checkpoint, validate_shapes


@pytest.fixture
def checkpoint_config(tmp_path):
    model = {
        "model_type": "slanext",
        "vision_config": VISION.copy(),
        "post_conv_in_channels": 256,
        "post_conv_out_channels": 512,
        "out_channels": 50,
        "hidden_size": 512,
        "max_text_length": 500,
        "loc_reg_num": 8,
    }
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))
    return tmp_path, model


@pytest.mark.parametrize("vision", [None, {**VISION, "qkv_bias": 1}])
def test_rejects_wrong_vision_json_types(checkpoint_config, vision):
    root, model = checkpoint_config
    model["vision_config"] = vision
    (root / "config.json").write_text(json.dumps(model))
    with pytest.raises(ValueError, match="topology"):
        check_config(root)


def test_rejects_duplicate_model_keys(checkpoint_config):
    root, model = checkpoint_config
    payload = json.dumps(model)
    (root / "config.json").write_text(payload[:-1] + ', "model_type": "slanext"}')
    with pytest.raises(ValueError, match="duplicate"):
        check_config(root)


def test_exact_checkpoint_shape_inventory():
    expected = checkpoint_shapes()
    assert expected["backbone.vision_tower.layers.0.attn.rel_pos_h"] == (27, 64)
    assert expected["backbone.vision_tower.layers.2.attn.rel_pos_h"] == (63, 64)
    assert expected["head.structure_attention_cell.rnn.weight_ih"] == (1536, 562)
    validate_shapes(expected)


def test_rejects_extra_missing_and_wrongly_shaped_weights():
    shapes = checkpoint_shapes()
    shapes["head.structure_attention_cell.input_to_hidden.bias"] = (512,)
    del shapes["backbone.post_conv.weight"]
    position = "backbone.vision_tower.layers.2.attn.rel_pos_h"
    shapes[position] = (67, 64)
    with pytest.raises(ValueError) as exc:
        validate_shapes(shapes)
    assert "input_to_hidden.bias" in str(exc.value)
    assert "post_conv.weight" in str(exc.value)
    assert position in str(exc.value)


def test_accepts_config_and_rejects_wrong_processor_type(checkpoint_config):
    root, model = checkpoint_config
    (root / "config.json").write_text(json.dumps(model))
    check_config(root)
    (root / "preprocessor_config.json").write_text(json.dumps({**PROCESSOR, "do_pad": 1}))
    with pytest.raises(ValueError, match="512-pixel RGB image processor"):
        check_config(root)


def test_rejects_bf16_from_header_without_loading_weights():
    shape_by_name = checkpoint_shapes()
    changed = "backbone.post_conv.weight"
    checkpoint = Mock()
    checkpoint.keys.return_value = shape_by_name.keys()
    checkpoint.get_slice.side_effect = lambda key: Mock(
        get_shape=Mock(return_value=shape_by_name[key]),
        get_dtype=Mock(return_value="BF16" if key == changed else "F16"),
    )
    with pytest.raises(ValueError, match=r"backbone[.]post_conv[.]weight: BF16"):
        validate_checkpoint(checkpoint)
    checkpoint.get_tensor.assert_not_called()
