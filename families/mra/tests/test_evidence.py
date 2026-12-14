# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import test_e2e as e2e


def test_sdk_cli_consistency_is_reported_as_contract_evidence(tmp_path, monkeypatch):
    scores = np.array([[0.1, 0.9]], dtype=np.float32)
    monkeypatch.setattr(e2e, "VOCABULARY", scores.shape[1])
    monkeypatch.setenv("TRTMC_NATIVE_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(e2e, "_cli", lambda _: {
        "positions": [{"token_id": e2e.SPECIAL_IDS["<mask>"]}],
        "logits": scores[0].tolist(),
    })

    def run(command, **kwargs):
        if Path(command[0]).name.startswith("test_mra_sdk_"):
            scores.tofile(command[-1])
            return SimpleNamespace(returncode=0, stderr="")
        return SimpleNamespace(
            returncode=1,
            stderr=(b"MRA needs 1 to 512 input token IDs; MRA input token ID is outside the vocabulary; "
                    b"MRA text exceeds the available token window; MRA expected valid UTF-8"),
        )

    monkeypatch.setattr(e2e.subprocess, "run", run)
    sdk_checks = e2e._fill_mask_contract(["trtmc"], tmp_path / "model", tmp_path,
                                         tmp_path, "A <mask>", [0, 50264, 2], scores)
    records = {}
    monkeypatch.setattr(e2e, "record_evidence", records.__setitem__)
    top = scores.argmax(axis=1)
    e2e._comparison(tmp_path, scores, scores, top, top, sdk_checks)
    scopes = {
        check["name"]: check["scope"]
        for check in records["reference_comparison"]["checks"]
    }
    assert scopes == {
        "logit_error": "independent_reference",
        "top_token": "independent_reference",
        "sdk_c_differences": "contract",
        "sdk_cpp_differences": "contract",
    }


def test_dense_negative_control_is_reported_as_contract_evidence():
    reference = np.array([[1.0, 2.0]], dtype=np.float32)
    check = e2e._dense_negative_control(reference + 0.5, reference)
    assert check["scope"] == "contract"
    assert check["actual"] == 0.5
    assert check["passed"]
    assert not e2e._dense_negative_control(reference, reference)["passed"]
