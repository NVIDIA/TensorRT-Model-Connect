# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
import yaml

from trtmc_aiperf_qual import suites
from trtmc_aiperf_qual.config import Environment

REPO = Path(__file__).resolve().parents[3]


def test_flores200_translation_suite_maps_extracted_prompt_to_source_text():
    suite_path = REPO / "apps/aiperf_qual/config/suites/flores200-en-fr-translation-1012.yaml"
    data = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    assert data["source"]["extract"]["field"] == "prompt"
    assert data["fields"] == {"prompt": "source_text"}


def test_esmfold2_requirements_include_pyarrow_for_uniref50_inputs():
    req = (REPO / "families/esmfold2/requirements.txt").read_text(encoding="utf-8")
    assert any(line.strip().startswith("pyarrow") for line in req.splitlines())


def test_build_suite_requests_optional_base_profile_controls(monkeypatch, tmp_path):
    captured: list[dict] = []

    def fake_catalog_records(source, environment):
        captured.append(dict(source))
        return [{"id": source["profile"], "request": {"seed": 42, "num_inference_steps": 40}}]

    monkeypatch.setattr(suites, "_catalog_testcase_records", fake_catalog_records)
    definition = {
        "suite": "edit-test",
        "version": 1,
        "source": {"kind": "inline", "records": [{"id": "s0", "prompt": "turn red to blue"}]},
        "selection": {"method": "first", "count": 1},
        "fields": {"prompt": "prompt"},
        "base_profile": "joyai-image-edit",
    }
    built = suites.build_suite(definition, Environment({"repo": str(REPO), "hf_datasets_cache": str(tmp_path)}))
    assert captured == [{"profile": "joyai-image-edit", "request_optional": True}]
    assert built.samples[0]["request"] == {"seed": 42, "num_inference_steps": 40, "prompt": "turn red to blue"}
