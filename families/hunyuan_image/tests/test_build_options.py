# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from io import StringIO

import pytest

from families.hunyuan_image.model import _geometry, _merges, _special_tokens


def test_qwen_merges_keeps_hash_tokens():
    assert _merges(StringIO("#version: 0.2\n# #\n## ##\n")) == [["#", "#"], ["##", "##"]]


@pytest.mark.parametrize("value", [False, True, 0, 64.0])
def test_explicit_noninteger_or_zero_geometry_is_rejected(value):
    with pytest.raises(ValueError):
        _geometry(value, 2048, 1000, 32)


@pytest.mark.parametrize("key", ["00", "+1", " 1", "١", "-1"])
def test_special_token_ids_are_canonical_decimal_strings(key):
    with pytest.raises(ValueError, match="canonical"):
        _special_tokens({"added_tokens_decoder": {key: {"content": "</s>"}}})


def test_cfg_parser_rejects_duplicate_nested_keys(tmp_path):
    from families.hunyuan_image.weights import read_json

    config = tmp_path / "config.json"
    config.write_text('{"nested": {"id": 0, "id": 1}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_json(config)
