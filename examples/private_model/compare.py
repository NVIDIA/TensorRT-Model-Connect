# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the saved PyTorch checkpoint with the actual deployment directory."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import load_file

from tiny import embed, make_model
from tools.e2e_evidence import evidence_stage, record_allclose_comparison, record_evidence


@pytest.mark.e2e
@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize(
    "case_name,text",
    [
        ("letter_a", "a"),
        ("letter_b", "b"),
        ("letter_c", "c"),
        ("repeated", "abca"),
        ("bias_only", "xyz"),
        ("mixed", "A-b!cc"),
    ],
)
def test_bundle_e2e(case_name, text, request):
    selected = request.config.getoption("--e2e-testcase")
    if selected and case_name not in selected:
        pytest.skip("Another input was selected")
    lab = Path("build-private").resolve()
    deploy = lab / "deploy"
    bundle = Path(os.environ.get("ABC_BUNDLE", deploy / "abc.bundle"))
    record_evidence("inputs", {"text": text})
    record_evidence("checkpoint", {"bundle_file": bundle.name, "model_type": "private_abc"})
    with evidence_stage("reference"):
        model = make_model()
        model.load_state_dict(load_file(lab / "checkpoint/model.safetensors"))
        expected = embed(model, text)
        record_evidence("reference", {"values": expected, "dim": len(expected)})
    with evidence_stage("native"):
        command = [deploy / "trtmc", "embed", bundle, "--runtime-root", deploy, "--text", text]
        result = json.loads(subprocess.check_output(command, text=True))
        record_evidence("native", result)
    with evidence_stage("compare"):
        assert result["dim"] == len(expected)
        actual = result["values"]
        assert np.isfinite(expected).all() and np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, atol=0, rtol=0, equal_nan=False)
        record_allclose_comparison(
            "Model Connect vs PyTorch", actual, expected, atol=0, rtol=0, equal_nan=False
        )
