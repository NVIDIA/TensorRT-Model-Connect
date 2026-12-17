# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from families.pp_doclayout_v2.config import validate_config


@pytest.fixture
def configs():
    root = Path(__file__).parent / "data"
    return tuple(
        json.loads((root / name).read_text())
        for name in ("config.json", "preprocessor_config.json")
    )


def test_valid_config(configs):
    assert len(validate_config(*configs)["labels"]) == 25


@pytest.mark.parametrize("value", [True, "300", 300.0, None, 301])
def test_query_count_is_validated(configs, value):
    config, processor = configs
    config["num_queries"] = value
    with pytest.raises(ValueError, match="num_queries"):
        validate_config(config, processor)


def test_reading_order_mapping_is_bounded(configs):
    config, processor = configs
    config["class_order"][0] = -1
    with pytest.raises(ValueError, match="class_order"):
        validate_config(config, processor)


def test_preprocessing_mismatch_is_rejected(configs):
    config, processor = configs
    processor["resample"] = 2
    with pytest.raises(ValueError, match="resample"):
        validate_config(config, processor)


def test_builder_rejects_unsupported_graph_transform_before_reading_checkpoint(tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.pp_doclayout_v2.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "unused.bundle",
        family="pp_doclayout_v2",
        task="image_to_boxes",
        precision="fp32",
        graph_transform=lambda graph: graph,
    )
    with pytest.raises(ValueError, match="graph_transform"):
        build(request, None)


def test_geometry_frequencies_follow_the_reference_even_dimension_indices():
    from families.pp_doclayout_v2.config import relation_frequencies

    assert relation_frequencies() == pytest.approx(
        [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001],
        rel=1e-7,
        abs=0.0,
    )


def test_checkpoint_tensor_schema_rejects_short_embedding_table():
    from families.pp_doclayout_v2.weights import validate_tensor_schema
    from families.pp_doclayout_v2.weight_shapes import CHECKPOINT_SHAPES

    observed = {name: ("F32", shape) for name, shape in CHECKPOINT_SHAPES.items()}
    tensor = "reading_order.embeddings.x_position_embeddings.weight"
    observed[tensor] = ("F32", (999, 171))
    with pytest.raises(ValueError, match=tensor):
        validate_tensor_schema(observed)


def test_checkpoint_tensor_schema_rejects_unexpected_names_and_half_storage():
    from families.pp_doclayout_v2.weights import validate_tensor_schema
    from families.pp_doclayout_v2.weight_shapes import CHECKPOINT_SHAPES

    observed = {name: ("F32", shape) for name, shape in CHECKPOINT_SHAPES.items()}
    validate_tensor_schema(observed)
    tensor = "model.enc_score_head.bias"
    observed[tensor] = ("F16", observed[tensor][1])
    with pytest.raises(ValueError, match=tensor):
        validate_tensor_schema(observed)
    observed["unexpected.weight"] = observed.pop(tensor)
    with pytest.raises(ValueError, match="unexpected.weight"):
        validate_tensor_schema(observed)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("hidden_act", "silu"),
        ("hidden_act", None),
        ("stem_strides", [1, 1, 1, 2, 1]),
        ("stage_downsample", [False, True, False, True]),
        ("stage_light_block", [False, False, False, True]),
        ("use_learnable_affine_block", True),
    ],
)
def test_backbone_rejects_overrides_that_change_the_fixed_graph(configs, name, value):
    config, processor = configs
    config["backbone_config"][name] = value
    with pytest.raises(ValueError, match=rf"backbone_config\.{name}"):
        validate_config(config, processor)


def test_backbone_accepts_explicit_reference_activation(configs):
    config, processor = configs
    config["backbone_config"]["hidden_act"] = "relu"
    assert len(validate_config(config, processor)["labels"]) == 25


@pytest.mark.parametrize(
    ("section", "name", "value"),
    [
        (None, "use_timm_backbone", True),
        (None, "use_pretrained_backbone", True),
        (None, "backbone", "some-other-backbone"),
        (None, "backbone_kwargs", {"out_indices": [0, 1, 2]}),
        ("backbone_config", "out_indices", [1, 2, 3]),
        ("backbone_config", "depths", [1, 2, 3]),
        ("backbone_config", "hidden_sizes", [1, 2, 3, 4]),
    ],
)
def test_backbone_rejects_incompatible_source_or_feature_selection(configs, section, name, value):
    config, processor = configs
    (config[section] if section else config)[name] = value
    with pytest.raises(ValueError, match=name):
        validate_config(config, processor)


@pytest.mark.parametrize(
    "name", ["use_timm_backbone", "use_pretrained_backbone", "backbone", "backbone_kwargs"]
)
def test_omitted_backbone_source_matches_explicit_default(configs, name):
    config, processor = configs
    explicit = validate_config(config, processor)
    del config[name]
    assert validate_config(config, processor) == explicit


@pytest.mark.parametrize("name", ["use_timm_backbone", "use_pretrained_backbone"])
def test_null_backbone_source_switch_is_rejected(configs, name):
    config, processor = configs
    config[name] = None
    with pytest.raises(ValueError, match=name):
        validate_config(config, processor)
