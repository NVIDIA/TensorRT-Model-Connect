# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import yaml

from trtmc_aiperf_qual.config import CONFIG_ROOT, Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _check_fields(actual, expected):
    if isinstance(expected, dict):
        for key, value in expected.items():
            _check_fields(actual[key], value)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for item, value in zip(actual, expected, strict=True):
            _check_fields(item, value)
    else:
        assert actual == expected


@pytest.mark.parametrize("path", sorted((REPO / "families").glob("*/tests/qualification_profiles.json")),
                         ids=lambda path: path.parents[1].name)
def test_family_profile_expectations(path):
    """Exercise the application resolver against the owning family's qualification expectations."""
    cases = json.loads(path.read_text())
    tasks = yaml.safe_load((CONFIG_ROOT / "tasks.yaml").read_text())["tasks"]
    env = Environment({"repo": str(REPO)})
    for case in cases:
        if "task_absolute" in case:
            assert tasks[case["task"]].get("absolute", []) == case["task_absolute"]
        _check_fields(resolve_model(case["model"], env), case["expected"])
