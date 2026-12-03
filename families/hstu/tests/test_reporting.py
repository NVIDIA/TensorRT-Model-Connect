# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from families.hstu.tests import test_e2e as e2e
from tools import e2e_evidence as evidence


@pytest.mark.parametrize("failure", ["reference", "native"])
def test_second_seed_failure_retains_only_its_completed_scores(tmp_path, monkeypatch, failure):
    case_name = "dlrmv3-fp32-default-b1"
    directory = tmp_path / "dlrmv3-default-fp32"
    directory.mkdir()
    e2e.Config().save(directory)
    (directory / "checkpoint_provenance.json").write_text("{}")
    monkeypatch.setenv("TRTMC_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(e2e, "load_weights", lambda *args: {})
    first = {"scores": np.array([[42, 41]], dtype=np.float32)}
    second = {"scores": np.array([[43, 42]], dtype=np.float32)}
    oracle, native = Mock(), Mock()
    error = RuntimeError("seed 43 scoring failure")
    oracle.score.side_effect = [first, error if failure == "reference" else second]
    native.score.side_effect = [first, error]
    monkeypatch.setattr(e2e, "Reference", lambda *args: oracle)
    monkeypatch.setattr(e2e, "NativeClient", lambda *args, **kwargs: nullcontext(native))
    recorder = evidence.Evidence(tmp_path / "report", family="hstu", case=case_name,
                                 source_revision="a" * 40, roots=(tmp_path,))
    token = evidence._ACTIVE.set(recorder)
    try:
        with pytest.raises(RuntimeError, match="seed 43 scoring failure"):
            e2e.test_dlrmv3_e2e(case_name, tmp_path, tmp_path, tmp_path)
    finally:
        evidence._ACTIVE.reset(token)

    assert recorder.data["inputs"]["seed"] == 43
    assert recorder.data["native"] == {}
    assert oracle.score.call_count == 2
    assert native.score.call_count == (1 if failure == "reference" else 2)
    if failure == "reference":
        assert recorder.data["reference"] == {}
    else:
        assert recorder.data["reference"]["seed"] == 43
        assert recorder.data["reference"]["scores"]["preview"] == [43, 42]
    for role in ("native", "reference"):
        assert any(obs["name"] == role and obs["value"].get("seed") == 42
                   for obs in recorder.data["observations"])
