# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest

from families.longcat_image import model
from families.longcat_image.tests.test_e2e import CASES, _require_selection


@pytest.mark.parametrize(
    "relative_path,field,value",
    [
        ("text_processor/preprocessor_config.json", "rescale_factor", 0.01),
        ("text_processor/preprocessor_config.json", "resample", 2),
        ("tokenizer/tokenizer_config.json", "padding_side", "left"),
        ("tokenizer/tokenizer_config.json", "pad_token", "<|im_end|>"),
        ("text_encoder/config.json", "rope_scaling", {
            "type": "mrope", "mrope_section": [16, 24, 24], "rope_type": "linear", "factor": 2.0,
        }),
        ("text_encoder/config.json", "rope_parameters", {"rope_type": "linear", "factor": 2.0}),
        ("text_encoder/config.json", "text_config", {"rope_theta": 250_000.0}),
    ],
)
def test_checkpoint_rejects_unsupported_input_settings(tmp_path, monkeypatch, relative_path, field, value):
    check_json = model._checked_json
    dest = tmp_path / relative_path
    dest.parent.mkdir(parents=True)

    def check(root, path, expected, defaults=None):
        if path == relative_path:
            dest.write_text(json.dumps(expected | {field: value}), encoding="utf-8")
            return check_json(root, path, expected, defaults)
        return None

    monkeypatch.setattr(model, "_checked_json", check)
    with pytest.raises(ValueError, match=f"unsupported {field}"):
        model._validate_checkpoint(tmp_path)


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


def test_nested_duplicate_checkpoint_keys_are_rejected(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"vision_config":{"num_heads":44,"num_heads":16}}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Duplicate JSON field num_heads"):
        model._checked_json(tmp_path, "config.json", {"vision_config": {"num_heads": 16}})


def test_mixed_selection_rejects_unknown_testcase():
    case = next(iter(CASES))
    options = {"--e2e-testcase": [f"{case},misspelled-case"]}
    item = SimpleNamespace(name=f"test_e2e[{case}]", callspec=SimpleNamespace(params={"case_name": case}))
    request = SimpleNamespace(config=SimpleNamespace(getoption=options.get), session=SimpleNamespace(items=[item]))
    with pytest.raises(pytest.fail.Exception, match="misspelled-case"):
        _require_selection(case, request)


def test_case_model_and_testcase_must_overlap(monkeypatch):
    from families.longcat_image.tests import test_e2e

    monkeypatch.setattr(test_e2e, "CASES", {"case-a": {}, "case-b": {}})
    options = {"--e2e-model": ["case-a"], "--e2e-testcase": ["case-b"]}
    items = [SimpleNamespace(name=f"test_e2e[{case}]", callspec=SimpleNamespace(params={"case_name": case}))
             for case in ("case-a", "case-b")]
    request = SimpleNamespace(config=SimpleNamespace(getoption=options.get), session=SimpleNamespace(items=items))
    with pytest.raises(pytest.fail.Exception, match="case-b"):
        _require_selection("case-b", request)
