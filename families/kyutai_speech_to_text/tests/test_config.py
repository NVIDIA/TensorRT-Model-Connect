# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.kyutai_speech_to_text.config import check_values, read_json


def test_required_fields_have_exact_type():
    with pytest.raises(ValueError, match="use_cache"):
        check_values({"use_cache": 1}, {"use_cache": True})


def test_required_fields_distinguish_missing_and_null():
    with pytest.raises(ValueError, match="sliding_window"):
        check_values({"sliding_window": None}, {"sliding_window": 375})
    with pytest.raises(ValueError, match="sliding_window"):
        check_values({}, {"sliding_window": 375})


def test_duplicate_checkpoint_keys_rejected(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"codec_config": {"hidden_size": 512, "hidden_size": 1}}')
    with pytest.raises(ValueError, match="hidden_size"):
        read_json(config)
    config.write_text(json.dumps({"codec_config": {"hidden_size": 512}}))
    assert read_json(config)["codec_config"]["hidden_size"] == 512


def test_mimi_mask_excludes_future_and_expired_frames():
    import numpy as np

    from families.kyutai_speech_to_text.mimi import sliding_mask

    masked = sliding_mask(254, 250)[0]
    assert masked[0, 0] == 0 and masked[0, 1] == -np.inf
    assert masked[249, 0] == 0
    assert masked[250, 0] == -np.inf and masked[250, 1] == 0
    assert masked[251, 0] == -np.inf and masked[251, 1] == 0
    assert masked[252, 2] == -np.inf and masked[252, 3] == 0


@pytest.mark.parametrize("actual, expected", [
    ({"ratios": [8.0, 6, 5, 4]}, {"ratios": [8, 6, 5, 4]}),
    ({"decoder": [{"start": True}]}, {"decoder": [{"start": 1}]}),
])
def test_nested_configuration_rejects_coercion(actual, expected):
    with pytest.raises(ValueError, match="Kyutai requires"):
        check_values(actual, expected)
