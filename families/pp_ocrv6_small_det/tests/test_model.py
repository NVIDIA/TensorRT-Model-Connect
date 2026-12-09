# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.pp_ocrv6_small_det.model import _read_config, build
from families.pp_ocrv6_small_det.weights import expected_shapes, validate_weight_shapes
from tensorrt_model_connect import BuildRequest


def test_duplicate_fields_cannot_hide_an_invalid_topology(tmp_path):
    source = tmp_path / "config.json"
    source.write_text('{"backbone_config":{"num_channels":9,"num_channels":3}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate.*num_channels"):
        _read_config(source)


def test_weight_shapes_detect_wrong_head_and_extra_bias():
    shapes = expected_shapes()
    validate_weight_shapes(shapes)
    with pytest.raises(ValueError, match="unexpected=.*stem1"):
        validate_weight_shapes({**shapes, "model.backbone.encoder.convolution.stem1.bias": (64,)})
    with pytest.raises(ValueError, match="weight shape.*head.conv_final"):
        validate_weight_shapes({**shapes, "head.conv_final.weight": (1, 64, 2, 2)})
    del shapes["head.conv_final.bias"]
    with pytest.raises(ValueError, match="missing=.*head.conv_final.bias"):
        validate_weight_shapes(shapes)


def test_rejects_dynamic_kv_before_accessing_the_checkpoint(tmp_path):
    request = BuildRequest(
        model_dir=tmp_path / "absent",
        output_path=tmp_path / "detector.bundle",
        family="pp_ocrv6_small_det",
        task="image_to_boxes",
        precision="fp32",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="does not support dynamic_kv_cache"):
        build(request, None)


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_rejects_unsupported_reduced_precision_before_loading_weights(tmp_path, precision):
    request = BuildRequest(
        model_dir=tmp_path / "absent",
        output_path=tmp_path / "detector.bundle",
        family="pp_ocrv6_small_det",
        task="image_to_boxes",
        precision=precision,
    )
    with pytest.raises(ValueError, match="supports only fp32"):
        build(request, None)
