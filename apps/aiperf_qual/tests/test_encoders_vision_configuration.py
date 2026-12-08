# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family configuration and parity coverage tests."""

from pathlib import Path

from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_unblocked_encoders_and_vision_parity_profiles_are_executable():
    from trtmc_aiperf_qual import matrix, models, selection

    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    profiles = (
        "deberta-v3-base",
        "deberta-v3-base-fp16",
        "gte-base-en-v1_5",
        "gte-base-en-v1_5-fp16",
        "gte-base-en-v1_5-fp8",
        "nomic-embed-text-v1_5",
        "nomic-embed-text-v1_5-fp16",
        "dit-base-rvlcdip",
        "table-transformer-structure-recognition",
        "table-transformer-structure-recognition-fp16",
    )
    for profile in profiles:
        assert catalog[profile].excluded is None, (profile, catalog[profile].excluded)
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])

    nomic = models.resolve_model("nomic-embed-text-v1_5-fp16", env)
    assert nomic["reference"]["adapter"] == "families/nomic_bert/reference/adapter.py"
    assert nomic["absolute"][0]["suite_definition"]["request"] == {"role": "document"}
    assert nomic["absolute"][1]["suite_definition"]["fields"] == {"text": "prompt", "task": "role"}

    dit = models.resolve_model("dit-base-rvlcdip", env)
    assert dit["absolute"][0]["suite"] == "logit-parity"
    assert dit["reference"]["options"]["processor_kwargs"] == {"use_fast": False}

    tbl = models.resolve_model("table-transformer-structure-recognition-fp16", env)
    assert tbl["absolute"][0]["suite"] == "table-detection-parity"
