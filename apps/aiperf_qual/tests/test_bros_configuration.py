# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification executability tests for BROS document encoding."""

from pathlib import Path

from trtmc_aiperf_qual import matrix, selection
from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_bros_document_encoding_is_ready_and_executable():
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    assert "bros-base-uncased" in catalog and catalog["bros-base-uncased"].excluded is None
    entry = matrix.row(env, "bros-base-uncased")
    assert entry["executable"], entry["problem"]
    assert entry["native_path"] == "families/bros/reference/adapter.py"
