# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys

from families.ltx2.tests import test_e2e


def test_audio_trace_evidence_uses_the_current_sdk_process(tmp_path, monkeypatch):
    trace_root = tmp_path / "configured"
    evidence_root = tmp_path / "testcase"
    evidence_root.mkdir()
    monkeypatch.setenv("TRTMC_LTX2_TRACE_DIR", str(trace_root))
    recorded = {}
    monkeypatch.setattr(test_e2e, "record_evidence", recorded.__setitem__)
    child = """
import json
import os
from pathlib import Path

root = Path(os.environ["TRTMC_LTX2_TRACE_DIR"])
for name, pid, output in (("run-other", -1, b"other"), ("run-sdk", os.getpid(), b"current")):
    run = root / name
    run.mkdir(parents=True)
    (run / "trace.json").write_text(json.dumps({"process_id": pid, "status": "complete"}))
    (run / "final_audio_latents.f32").write_bytes(output)
"""

    test_e2e._run_native_sdk([sys.executable, "-c", child], evidence_root, collect_trace=True)

    path = recorded["native_audio_trace"]["final_audio_latents"]
    assert path.is_relative_to(evidence_root)
    assert path.read_bytes() == b"current"
    assert (trace_root / "run-sdk" / path.name).read_bytes() == b"current"
