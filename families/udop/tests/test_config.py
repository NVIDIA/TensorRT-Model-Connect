# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.udop.config import _EXPECTED_MODEL, _PREPROCESS, check_config


def _write_config(path, model):
    (path / "config.json").write_text(json.dumps(model), encoding="utf-8")
    (path / "preprocessor_config.json").write_text(json.dumps(_PREPROCESS), encoding="utf-8")


def test_absent_decoder_layers_use_reference_default(tmp_path):
    settings = _EXPECTED_MODEL.copy()
    settings.pop("num_decoder_layers")
    _write_config(tmp_path, settings)
    check_config(tmp_path)


@pytest.mark.parametrize("decoder_layers", [None, True, 24.0, 12])
def test_explicit_invalid_decoder_layer_count_is_rejected(tmp_path, decoder_layers):
    _write_config(tmp_path, {**_EXPECTED_MODEL, "num_decoder_layers": decoder_layers})
    with pytest.raises(ValueError, match="num_decoder_layers"):
        check_config(tmp_path)


def test_omitted_image_settings_use_reference_defaults(tmp_path):
    _write_config(tmp_path, _EXPECTED_MODEL)
    compatible = {name: _PREPROCESS[name] for name in ("image_mean", "image_std")}
    path = tmp_path / "preprocessor_config.json"
    path.write_text(json.dumps(compatible), encoding="utf-8")
    check_config(tmp_path)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="image_mean"):
        check_config(tmp_path)


@pytest.mark.parametrize("scale", [None, "0.00392156862745098", 1.0])
def test_explicit_incompatible_image_scale_is_rejected(tmp_path, scale):
    _write_config(tmp_path, _EXPECTED_MODEL)
    settings = {**_PREPROCESS, "rescale_factor": scale}
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(ValueError, match="rescale_factor"):
        check_config(tmp_path)


def test_weight_header_rejects_wrong_precision_and_shape(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file

    from families.udop.checkpoint import check_weight_header

    path = tmp_path / "weights.safetensors"
    expected = {"shared.weight": (2, 3)}
    for dtype, shape in ((np.float16, (2, 3)), (np.float32, (3, 2))):
        save_file({"shared.weight": np.zeros(shape, dtype=dtype)}, path)
        with pytest.raises(ValueError, match="shared.weight must be F32"):
            check_weight_header(path, expected)
    save_file({"shared.weight": np.zeros((2, 3), dtype=np.float32)}, path)
    check_weight_header(path, expected)
