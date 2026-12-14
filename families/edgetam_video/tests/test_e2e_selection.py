# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only verification of E2E selector and BuildRequest contract guards."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from tensorrt_model_connect import BuildRequest

from families.edgetam_video import model as model_module
from families.edgetam_video.tests import test_e2e


class _DummyConfig:
    def __init__(self, models=None, testcases=None, models_file=None):
        self._opts = {
            "--e2e-model": models or [],
            "--e2e-testcase": testcases or [],
            "--e2e-models-file": models_file,
        }

    def getoption(self, name: str):
        return self._opts[name]


def test_e2e_selector_rejects_empty_match_when_family_named() -> None:
    names, enabled = test_e2e._selected_cases(_DummyConfig())
    assert not enabled and set(names) == {"edgetam-hf-fp32", "edgetam-hf-fp16"}

    names_other, enabled_other = test_e2e._selected_cases(_DummyConfig(models=["qwen"]))
    assert enabled_other and names_other == []

    with pytest.raises(pytest.UsageError, match="edgetam_video"):
        test_e2e._selected_cases(
            _DummyConfig(models=["edgetam_video"], testcases=["nonexistent-case"])
        )

    # Multi-family selection where a sibling family owns the testcase must NOT abort collection.
    multi_names, multi_enabled = test_e2e._selected_cases(
        _DummyConfig(models=["edgetam_video", "clef"], testcases=["clef-invoice"])
    )
    assert multi_enabled and multi_names == []

    # Sibling family using `case={"name": ...}` instead of `case_name` must be recognized, while
    # unrelated parameters/manifest names/display IDs must NOT be treated as testcase names.
    sibling_item = SimpleNamespace(
        originalname="test_e2e",
        name="test_e2e[display-only-id]",
        fspath="/repo/families/clef/tests/test_e2e.py",
        get_closest_marker=lambda _m: None,
        callspec=SimpleNamespace(
            params={
                "manifest": {"family": "clef", "name": "clef-manifest"},
                "case": {"name": "clef-invoice"},
                "other_param": "unrelated-string",
            },
            id="display-only-id",
        ),
    )
    assert test_e2e._collect_item_case_and_models(sibling_item)[0] == {"clef-invoice"}

    # Unmatched multi-family selection must fail when no collected item owns the requested case,
    # including when a collected case belongs to an excluded sibling model.
    bad_req = SimpleNamespace(
        config=_DummyConfig(models=["edgetam_video", "typo"], testcases=["clef-invoice"]),
        session=SimpleNamespace(items=[sibling_item]),
    )
    with pytest.raises(pytest.fail.Exception, match="matches no collected E2E case"):
        test_e2e._resolve_unmatched(bad_req)

    # Valid sibling match skips EdgeTAM's unmatched placeholder cleanly, including when the sibling
    # family's test function does not match `test_*e2e*` (e.g. TrOCR `test_engines_match_the_reference`).
    trocr_item = SimpleNamespace(
        originalname="test_engines_match_the_reference",
        name="test_engines_match_the_reference[trocr-base-printed]",
        fspath="/repo/families/trocr/tests/test_e2e.py",
        get_closest_marker=lambda _m: None,
        callspec=SimpleNamespace(
            params={"case_name": "trocr-base-printed"},
            id="trocr-base-printed",
        ),
    )
    ok_req = SimpleNamespace(
        config=_DummyConfig(models=[], testcases=["trocr-base-printed"]),
        session=SimpleNamespace(items=[trocr_item]),
    )
    with pytest.raises(pytest.skip.Exception, match="another collected family owns"):
        test_e2e._resolve_unmatched(ok_req)

    ok_multi_req = SimpleNamespace(
        config=_DummyConfig(models=["edgetam_video", "clef"], testcases=["clef-invoice"]),
        session=SimpleNamespace(items=[sibling_item]),
    )
    with pytest.raises(pytest.skip.Exception, match="another collected family owns"):
        test_e2e._resolve_unmatched(ok_multi_req)


@pytest.mark.parametrize(
    "kwargs,err_type",
    [
        ({"task": "text_continuation"}, ValueError),
        ({"backend": "trt_rtx"}, ValueError),
        ({"precision": "bf16"}, ValueError),
        ({"quantization": "fp8"}, NotImplementedError),
        ({"fp32_layers": (0,)}, NotImplementedError),
        ({"max_batch_size": 2}, NotImplementedError),
        ({"tensor_parallel_size": 2}, NotImplementedError),
        ({"context_parallel_size": 2}, NotImplementedError),
        ({"dynamic_kv_cache": True}, NotImplementedError),
        ({"video_num_frames": 8}, NotImplementedError),
        ({"max_sequence_length": 128}, NotImplementedError),
    ],
)
def test_builder_rejects_unsupported_request_options(
    tmp_path: Path, kwargs: dict, err_type: type[Exception]
) -> None:
    base = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="edgetam_video",
        task="frames_points_to_mask_tracks",
        precision="fp32",
    )
    base.update(kwargs)
    req = BuildRequest(**base)
    with pytest.raises(err_type):
        model_module.build(req, SimpleNamespace())


def test_e2e_metrics_reject_nonfinite_later_frame() -> None:
    import numpy as np

    nat = np.ones((4, 8, 8), dtype=np.float32)
    ref = np.ones((4, 8, 8), dtype=np.float32)
    sc = np.ones((4,), dtype=np.float32)
    assert test_e2e._metrics(nat, ref, sc, sc)["iou"] == 1.0

    ref_nan = ref.copy()
    ref_nan[3, 2, 2] = np.nan
    with pytest.raises(AssertionError, match="non-finite"):
        test_e2e._metrics(nat, ref_nan, sc, sc)
