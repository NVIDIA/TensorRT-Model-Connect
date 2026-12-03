# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.longcat_image import model
from families.longcat_image.tests.test_e2e import CASES, _require_selection


@pytest.mark.parametrize("field,value", [("rescale_factor", 0.01), ("resample", 2)])
def test_checkpoint_preprocessing_rejects_mismatched_pixel_math(monkeypatch, field, value):
    def check(root, path, expected, defaults=None):
        if path == "text_processor/preprocessor_config.json":
            assert field in expected
            assert expected[field] != value
            assert defaults[field] == expected[field]

    monkeypatch.setattr(model, "_checked_json", check)
    model._validate_checkpoint(None)


def test_testcase_owned_by_other_family_is_skipped():
    def getoption(option):
        return ["other-case"] if option == "--e2e-testcase" else None

    item = SimpleNamespace(
        name="test_official_checkpoint_e2e[other-case]",
        callspec=SimpleNamespace(params={"case_name": "other-case"}),
    )
    request = SimpleNamespace(config=SimpleNamespace(getoption=getoption), session=SimpleNamespace(items=[item]))
    with pytest.raises(pytest.skip.Exception):
        _require_selection(next(iter(CASES)), request)


@pytest.mark.parametrize(
    "override",
    [
        {"normalizer": {"type": "NFKC"}},
        {"version": None},
        {"version": "2.0"},
        {"added_tokens": [{"id": 0, "content": "A", "lstrip": True}]},
        {"added_tokens": [{"id": 0, "content": "A", "special": None}]},
    ],
)
def test_tokenizer_rejects_layout_the_native_loader_does_not_support(override):
    from families.longcat_image.tokenizer_asset import QWEN_SPLIT_PATTERN, check_tokenizer_layout

    raw = {
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": QWEN_SPLIT_PATTERN}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
            ],
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False},
        "model": {"type": "BPE", "vocab": {"A": 0}, "merges": []},
    }
    check_tokenizer_layout(raw)
    with pytest.raises(ValueError, match="not supported"):
        check_tokenizer_layout(raw | override)


def test_tokenizer_requires_complete_byte_alphabet():
    from families.longcat_image.tokenizer_asset import check_tokenizer_ids

    with pytest.raises(ValueError, match="ByteLevel vocabulary"):
        check_tokenizer_ids({"model": {"vocab": {"A": 0}}}, 152064)


def test_required_tokenizer_padding_settings_are_checked(monkeypatch):
    checked = []

    def check(_root, path, expected, defaults=None):
        if path == "tokenizer/tokenizer_config.json":
            checked.append(path)
            assert expected["padding_side"] == defaults["padding_side"] == "right"
            assert expected["pad_token"] == "<|endoftext|>"

    monkeypatch.setattr(model, "_checked_json", check)
    model._validate_checkpoint(None)
    assert checked


def test_nested_duplicate_checkpoint_keys_are_rejected(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"vision_config":{"num_heads":44,"num_heads":16}}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Duplicate JSON field num_heads"):
        model._checked_json(tmp_path, "config.json", {"vision_config": {"num_heads": 16}})
