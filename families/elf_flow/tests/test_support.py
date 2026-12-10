# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from families.elf_flow.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.mark.parametrize(
    ("profile", "primary"),
    [
        ("de-en", "conditional_text_generation"),
        ("xsum", "conditional_text_generation"),
        ("owt", "unconditional_text_generation"),
    ],
)
def test_checkpoint_discovery_matches_manifest(profile, primary):
    files = (f"ELF-B-{profile}.yml", "checkpoint_0/_CHECKPOINT_METADATA", "checkpoint_0/manifest.ocdbt")
    found = describe(ModelMetadata({}, {}, files))
    manifest_path = Path(__file__).parent / "manifests" / f"elf-b-{profile}-l0.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert found.default_task == manifest["task"] == primary
    assert "text_generation" in found.tasks
    assert manifest["testcases"][0]["config"]["sde_gamma"] == 0.0
    assert bool(manifest["testcases"][0].get("prompt")) == (profile != "owt")
    assert describe(ModelMetadata({}, {}, files[:-1])) is None


def test_json_checkpoint_uses_its_source_length():
    assert describe(ModelMetadata({"model_type": "mistral", "max_input_length": 5}, {})) is None
    for key in ("max_input_length", "elf_max_input_length"):
        for value in (4, 4.0, 4.5, "4", " +4 "):
            support = describe(ModelMetadata({"model_type": "elf", key: value}, {}))
            assert support.default_task == "conditional_text_generation"
    for value in (0, -1, 0.5, "invalid", float("inf"), ["4"]):
        support = describe(ModelMetadata({"model_type": "elf", "max_input_length": value}, {}))
        assert support.default_task == "unconditional_text_generation"
    fallback = describe(ModelMetadata({"model_type": "elf", "max_input_length": 0, "elf_max_input_length": 4.0}, {}))
    assert fallback.default_task == "conditional_text_generation"
