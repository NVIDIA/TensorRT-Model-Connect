# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest

from families.beit.config import load_config
from families.beit.model import build
from tensorrt_model_connect import BuildRequest


@pytest.fixture
def config_folder(tmp_path):
    labels = (
        "letter",
        "form",
        "email",
        "handwritten",
        "advertisement",
        "scientific report",
        "scientific publication",
        "specification",
        "file folder",
        "news article",
        "budget",
        "invoice",
        "presentation",
        "questionnaire",
        "resume",
        "memo",
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "beit",
                "architectures": ["BeitForImageClassification"],
                "image_size": 224,
                "patch_size": 16,
                "num_channels": 3,
                "hidden_size": 768,
                "intermediate_size": 3072,
                "num_attention_heads": 12,
                "num_hidden_layers": 12,
                "hidden_act": "gelu",
                "use_absolute_position_embeddings": True,
                "use_relative_position_bias": False,
                "use_shared_relative_position_bias": False,
                "use_mean_pooling": True,
                "use_mask_token": False,
                "id2label": dict(enumerate(labels)),
                "layer_norm_eps": 1e-12,
                "layer_scale_init_value": 0.1,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "size": 224,
                "do_resize": True,
                "resample": 2,
                "do_center_crop": False,
                "do_normalize": True,
                "image_mean": [0.5] * 3,
                "image_std": [0.5] * 3,
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_pinned_configuration_and_weight_schema(config_folder):
    config = load_config(config_folder)
    assert config.eps == 1e-12
    assert config.labels[11] == "invoice"
    shapes = config.weight_shapes()
    block = "beit.encoder.layer.0"
    assert shapes[f"{block}.lambda_1"] == shapes[f"{block}.lambda_2"] == (768,)
    assert f"{block}.attention.attention.key.bias" not in shapes
    assert shapes["beit.pooler.layernorm.weight"] == (768,)
    assert shapes["beit.embeddings.position_embeddings"] == (1, 197, 768)
    assert sum(math.prod(shape) for shape in shapes.values()) == 85_820_176


@pytest.mark.parametrize(
    ("filename", "field", "value"),
    [
        ("config.json", "hidden_size", 767),
        ("config.json", "use_mean_pooling", False),
        ("config.json", "use_relative_position_bias", True),
        ("config.json", "layer_norm_eps", 0.0),
        ("config.json", "layer_scale_init_value", 0.0),
        ("preprocessor_config.json", "do_center_crop", True),
        ("preprocessor_config.json", "resample", 3),
        ("preprocessor_config.json", "image_std", [0.5, 0.0, 0.5]),
    ],
)
def test_unsupported_fields_are_rejected(config_folder, filename, field, value):
    path = config_folder / filename
    values = json.loads(path.read_text(encoding="utf-8"))
    values[field] = value
    path.write_text(json.dumps(values), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        load_config(config_folder)


def test_duplicate_config_keys_are_rejected(config_folder):
    path = config_folder / "config.json"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace("{", '{"hidden_size": 767, ', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate.*hidden_size"):
        load_config(config_folder)


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_unqualified_precision_is_rejected_before_loading_weights(tmp_path, precision):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "output.bundle",
        family="beit",
        task="image_to_class_scores",
        precision=precision,
    )
    with pytest.raises(ValueError, match="unquantized fp16 or fp32"):
        build(request, None)
