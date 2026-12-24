# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from trtmc_aiperf_qual import suites
from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path), "data_root": str(tmp_path)})


def test_json_manifest_max_chars_filters_overlong_sentences(tmp_path):
    manifest = tmp_path / "seedtts.json"
    payload = {
        "requests": [
            {"id": "short", "reference": "Hello world."},
            {"id": "too_long", "reference": "A" * 80},
            {"id": "exact", "reference": "B" * 58},
        ]
    }
    raw = json.dumps(payload).encode("utf-8")
    manifest.write_bytes(raw)
    source = {
        "kind": "json_manifest",
        "path": "seedtts.json",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "records": "requests",
        "max_chars_field": "reference",
        "max_chars": 58,
    }
    records = suites._json_manifest_records(source, _env(tmp_path))
    assert [r["id"] for r in records] == ["short", "exact"]


def test_udop_and_mms_tts_configs_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    udop = resolve_model("udop-large", env)
    assert udop["reference"]["adapter"] == "families/udop/reference/adapter.py"
    assert udop["reference"]["requirements"] == "families/udop/requirements.txt"
    assert udop["absolute"][0]["gate"]["checker"] == "families.udop.reference.validation:check_udop_parity"
    assert udop["absolute"][0]["suite_definition"]["source"]["module"] == "families/udop/reference/inputs.py"

    mms = resolve_model("mms-tts-eng", env)
    assert mms["reference"]["requirements"] == "families/vits/requirements.txt"
    assert mms["supplementary"][0]["suite"] == "seedtts-en-100-short"
    assert mms["performance"]["suite"]["suite"] == "seedtts-en-100-short"
