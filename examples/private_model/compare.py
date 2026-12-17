# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the deployed model with the independently saved PyTorch results."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tools.e2e_evidence import evidence_stage, record_allclose_comparison, record_evidence


@pytest.mark.e2e
@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("case_name", ["car", "lighthouse", "plant", "person", "minivan"])
def test_resnet18_e2e(case_name, request):
    selected = request.config.getoption("--e2e-testcase")
    if selected and case_name not in selected:
        pytest.skip("Another input was selected")
    lab = Path("build-private-resnet18").resolve()
    image = Path(os.environ.get("RESNET18_INPUTS", lab / "inputs")) / f"{case_name}.png"
    record_evidence("inputs", {"image": image.name})
    with evidence_stage("reference"):
        ref = json.loads((lab / "inputs" / f"{case_name}.json").read_text())
        record_evidence("reference", ref)
    with evidence_stage("native"):
        cmd = ["./trtmc", "classify", "resnet18.bundle", "--runtime-root", ".", "--image", image]
        result = json.loads(subprocess.check_output(cmd, cwd=lab / "deploy", text=True))
        record_evidence("native", result)
    with evidence_stage("compare"):
        actual, expected = np.array(result["logits"]), np.array(ref["logits"])
        assert expected.shape == actual.shape == (1000,)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        assert result["top_class"] == ref["top_class"] == int(actual.argmax()), (
            f"Expected class {ref['top_class']}, got {result['top_class']}"
        )
        atol, rtol = 1e-4, 1e-5
        np.testing.assert_allclose(
            result["top_score"], ref["top_score"], atol=atol, rtol=rtol, equal_nan=False
        )
        record_allclose_comparison(
            "Winning probability",
            [result["top_score"]],
            [ref["top_score"]],
            atol=atol,
            rtol=rtol,
            equal_nan=False,
        )
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False)
        record_allclose_comparison(
            "ResNet-18 logits", actual, expected, atol=atol, rtol=rtol, equal_nan=False
        )
