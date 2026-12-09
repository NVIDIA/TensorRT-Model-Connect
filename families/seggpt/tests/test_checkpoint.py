# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.seggpt.checkpoint import (
    MODEL_FIELDS,
    PROCESSOR_FIELDS,
    load_configuration,
    weight_shapes,
)


def test_checkpoint_topology_and_processor(tmp_path):
    config = tmp_path / "config.json"
    processor = tmp_path / "preprocessor_config.json"
    config.write_text(json.dumps(MODEL_FIELDS))
    processor.write_text(json.dumps(PROCESSOR_FIELDS))
    load_configuration(tmp_path)

    config.write_text(json.dumps(MODEL_FIELDS | {"merge_index": 2.0}))
    with pytest.raises(ValueError, match="merge_index"):
        load_configuration(tmp_path)

    config.write_text(json.dumps(MODEL_FIELDS))
    processor.write_text(json.dumps(PROCESSOR_FIELDS | {"resample": True}))
    with pytest.raises(ValueError, match="resample"):
        load_configuration(tmp_path)


def test_weight_shapes_cover_the_pinned_checkpoint():
    from math import prod

    shapes = weight_shapes()
    assert sum(prod(shape) for shape in shapes.values()) == 370_723_203
    assert shapes["model.encoder.layers.23.attention.rel_pos_h"] == (111, 64)
    assert shapes["decoder.decoder_embed.weight"] == (16384, 4096)
