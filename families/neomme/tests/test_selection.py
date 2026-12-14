# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for fail-closed E2E case selection in families/neomme/tests/test_e2e.py."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import families.neomme.tests.test_e2e as e2e_mod
from families.neomme.tests.test_e2e import (
    CASES,
    _UNMATCHED,
    _has_other_runnable_e2e,
    _select_case_names,
)


def _fake_config(models=None, cases=None, models_file=None):
    mapping = {
        "--e2e-model": models or [],
        "--e2e-testcase": cases or [],
        "--e2e-models-file": models_file,
    }
    return SimpleNamespace(getoption=lambda name, default=None: mapping.get(name, default))


def test_select_by_family_and_case() -> None:
    cfg = _fake_config(models=["neomme"], cases=["neomme-260m-bf16-image"])
    enabled, selected = _select_case_names(cfg, env={})
    assert enabled is True
    assert selected == ["neomme-260m-bf16-image"]


def test_disjoint_family_and_case_emits_unmatched_sentinel() -> None:
    cfg = _fake_config(models=["neomme-260m-fp16"], cases=["neomme-260m-bf16-image"])
    enabled, selected = _select_case_names(cfg, env={})
    assert enabled is True
    assert selected == [_UNMATCHED]

    # Mixed valid + typo NeoMME testcase selector must fail closed immediately at collection.
    typo_cfg = _fake_config(cases=["neomme-260m-bf16-image", "neomme-260m-bf16-imgae"])
    with pytest.raises(pytest.UsageError, match="Unknown NeoMME E2E selector"):
        _select_case_names(typo_cfg, env={})


def test_sibling_selection_detected_without_failing_neomme() -> None:
    e2e_plain = SimpleNamespace(kwargs={})
    sibling_with_manifest_meta = SimpleNamespace(
        originalname="test_e2e",
        name="test_e2e[bitnet-2b-4t-greedy]",
        nodeid="families/bitnet/tests/test_e2e.py::test_e2e[bitnet-2b-4t-greedy]",
        callspec=SimpleNamespace(params={"case_name": "bitnet-2b-4t-greedy"}),
        get_closest_marker=lambda m: SimpleNamespace(kwargs={"manifest": "bitnet-b1.58-2b-4t"})
        if m == "e2e"
        else None,
        user_properties=[],
        path="/repo/families/bitnet/tests/test_e2e.py",
    )
    # BitNet item without manifest metadata on the pytest item (only case_name="bitnet-2b-4t-greedy").
    bitnet_without_manifest_meta = SimpleNamespace(
        originalname="test_e2e",
        name="test_e2e[bitnet-2b-4t-greedy]",
        nodeid="families/bitnet/tests/test_e2e.py::test_e2e[bitnet-2b-4t-greedy]",
        callspec=SimpleNamespace(params={"case_name": "bitnet-2b-4t-greedy"}),
        get_closest_marker=lambda m: e2e_plain if m == "e2e" else None,
        user_properties=[],
        path="/repo/families/bitnet/tests/test_e2e.py",
    )
    # fast_foundation_stereo Middlebury-Q item always collected dynamically without skip or static parametrize.
    ffs_middlebury_runtime_skip = SimpleNamespace(
        originalname="test_middlebury_q_task_accuracy_e2e",
        name="test_middlebury_q_task_accuracy_e2e[fast-foundation-stereo-middlebury-q]",
        nodeid="families/fast_foundation_stereo/tests/test_e2e.py::test_middlebury_q_task_accuracy_e2e[fast-foundation-stereo-middlebury-q]",
        callspec=SimpleNamespace(params={"case_name": "fast-foundation-stereo-middlebury-q"}),
        get_closest_marker=lambda m: e2e_plain if m == "e2e" else None,
        user_properties=[],
        path="/repo/families/fast_foundation_stereo/tests/test_e2e.py",
    )
    sibling_skipped = SimpleNamespace(
        originalname="test_e2e",
        name="test_e2e[multilingual-e5-small-sts]",
        nodeid="families/bert/tests/test_e2e.py::test_e2e[multilingual-e5-small-sts]",
        callspec=SimpleNamespace(params={"case_name": "multilingual-e5-small-sts"}),
        get_closest_marker=lambda m: e2e_plain if m in ("e2e", "skip") else None,
        user_properties=[],
        path="/repo/families/bert/tests/test_e2e.py",
    )
    sibling_unmatched = SimpleNamespace(
        originalname="test_e2e",
        name="test_e2e[unmatched-selector]",
        nodeid="families/bert/tests/test_e2e.py::test_e2e[unmatched-selector]",
        get_closest_marker=lambda m: e2e_plain if m == "e2e" else None,
        user_properties=[],
        path="/repo/families/bert/tests/test_e2e.py",
    )
    # Static @pytest.mark.parametrize sibling item (BEVFusion) that skips at runtime when unselected.
    bevfusion_runtime_skip = SimpleNamespace(
        originalname="test_bevfusion_e2e",
        name="test_bevfusion_e2e[bevfusion-bev-fp32]",
        nodeid="families/bevfusion/tests/test_e2e.py::test_bevfusion_e2e[bevfusion-bev-fp32]",
        callspec=SimpleNamespace(params={"case_name": "bevfusion-bev-fp32"}),
        get_closest_marker=lambda m: e2e_plain if m in ("e2e", "parametrize") else None,
        user_properties=[],
        path="/repo/families/bevfusion/tests/test_e2e.py",
    )

    assert _has_other_runnable_e2e([sibling_with_manifest_meta]) is True
    assert (
        _has_other_runnable_e2e([sibling_with_manifest_meta], {"bitnet-b1.58-2b-4t"}, set())
        is True
    )
    assert _has_other_runnable_e2e([bitnet_without_manifest_meta], {"bitnet"}, set()) is True
    assert (
        _has_other_runnable_e2e(
            [bitnet_without_manifest_meta], set(), {"bitnet-2b-4t-greedy"}
        )
        is True
    )
    # Without explicit manifest metadata on the collected item, BitNet manifest-name selector fails closed.
    assert (
        _has_other_runnable_e2e([bitnet_without_manifest_meta], {"bitnet-b1.58-2b-4t"}, set())
        is False
    )
    # Middlebury-Q prefix selector (`--e2e-model fast-foundation`) must NOT match via prefix guessing.
    assert (
        _has_other_runnable_e2e([ffs_middlebury_runtime_skip], {"fast-foundation"}, set()) is False
    )
    assert _has_other_runnable_e2e([bevfusion_runtime_skip], {"bogus_model"}, set()) is False
    assert _has_other_runnable_e2e([bevfusion_runtime_skip], {"bev"}, set()) is False
    assert _has_other_runnable_e2e([bevfusion_runtime_skip], {"bevfusion-bev"}, set()) is False
    assert _has_other_runnable_e2e([bevfusion_runtime_skip], {"bevfusion"}, set()) is True
    assert (
        _has_other_runnable_e2e([bevfusion_runtime_skip], {"bevfusion-bev-fp32"}, set()) is True
    )
    # Multi-selector list where one selector has no evidence must fail closed.
    assert (
        _has_other_runnable_e2e([bitnet_without_manifest_meta], {"bitnet", "bogus_model"}, set())
        is False
    )
    assert _has_other_runnable_e2e([sibling_skipped, sibling_unmatched]) is False
    assert len(CASES) == 5

    # Exact manifest metadata exposed on a sibling item allows session-wide skip cleanly.
    bitnet_meta_req = SimpleNamespace(
        config=_fake_config(models=["bitnet-b1.58-2b-4t"], cases=[]),
        session=SimpleNamespace(items=[sibling_with_manifest_meta]),
    )
    with pytest.raises(pytest.skip.Exception):
        e2e_mod.test_e2e(_UNMATCHED, bitnet_meta_req, None, SimpleNamespace())

    # Explicit --e2e-model neomme with a sibling --e2e-testcase must fail closed rather than skip.
    req = SimpleNamespace(
        config=_fake_config(models=["neomme"], cases=["bitnet-2b-4t-greedy"]),
        session=SimpleNamespace(items=[sibling_with_manifest_meta]),
    )
    with pytest.raises(pytest.UsageError, match="per-family pytest session"):
        e2e_mod.test_e2e(_UNMATCHED, req, None, SimpleNamespace())

    # Unmatched, prefix-guessed, or unexposed-manifest selectors fail closed with per-family guidance.
    for bad_sel in (
        "bogus_model",
        "bevfusion-bev",
        "fast-foundation",
        "bitnet-b1.58-2b-4t",
    ):
        bogus_req = SimpleNamespace(
            config=_fake_config(models=[bad_sel], cases=[]),
            session=SimpleNamespace(
                items=[
                    bitnet_without_manifest_meta,
                    ffs_middlebury_runtime_skip,
                    bevfusion_runtime_skip,
                    sibling_skipped,
                    sibling_unmatched,
                ]
            ),
        )
        with pytest.raises(pytest.UsageError, match="per-family pytest session"):
            e2e_mod.test_e2e(_UNMATCHED, bogus_req, None, SimpleNamespace())


def test_empty_models_file_raises_usage_error(tmp_path) -> None:
    empty_file = tmp_path / "empty_models.txt"
    empty_file.write_text("# comment only\n\n", encoding="utf-8")
    cfg = _fake_config(models_file=str(empty_file))
    with pytest.raises(pytest.UsageError, match="contains no model selectors"):
        _select_case_names(cfg, env={})

    comma_only = _fake_config(models=[","])
    with pytest.raises(pytest.UsageError, match="no usable selector"):
        _select_case_names(comma_only, env={})
