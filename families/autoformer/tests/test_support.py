# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.autoformer.model import PROFILE, read_config
from families.autoformer.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_discovery_distinguishes_prediction_from_backbone():
    base = ModelMetadata({"model_type": "autoformer", "architectures": ["AutoformerModel"]}, {})
    assert describe(base) is None
    prediction = ModelMetadata(
        {"model_type": "autoformer", "architectures": ["AutoformerForPrediction"]}, {}
    )
    support = describe(prediction)
    assert support is not None
    assert support.tasks == ("series_to_point_forecast",)
    assert support.default_task == "series_to_point_forecast"
    assert support.default_precision == "fp32"


def test_checkpoint_config_is_bound_to_the_graph(tmp_path):
    file = tmp_path / "config.json"
    config = {**PROFILE, "architectures": ["AutoformerForPrediction"]}
    file.write_text(json.dumps(config), encoding="utf-8")
    assert read_config(tmp_path) == config
    file.write_text(json.dumps({**config, "input_size": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="requires input_size=1"):
        read_config(tmp_path)


def test_duplicate_checkpoint_fields_are_rejected(tmp_path):
    path = tmp_path / "config.json"
    config = {**PROFILE, "architectures": ["AutoformerForPrediction"]}
    text = json.dumps(config)
    path.write_text(text[:-1] + ', "input_size": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate field: input_size"):
        read_config(tmp_path)


@pytest.mark.parametrize("field", ["lags_sequence", "cardinality", "embedding_dimension"])
def test_integer_list_elements_cannot_be_floats(tmp_path, field):
    path = tmp_path / "config.json"
    malformed = [float(PROFILE[field][0]), *PROFILE[field][1:]]
    config = {**PROFILE, "architectures": ["AutoformerForPrediction"], field: malformed}
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=f"requires {field}"):
        read_config(tmp_path)
