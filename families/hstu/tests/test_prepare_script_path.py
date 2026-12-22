# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path


def test_hstu_prepare_adds_repo_root_not_parent_of_repo():
    prepare_py = Path(__file__).resolve().parent / "reference" / "prepare.py"
    repo_root = Path(__file__).resolve().parents[3]
    family = prepare_py.resolve().parents[2]
    assert family.parents[1] == repo_root
    src = prepare_py.read_text(encoding="utf-8")
    assert "FAMILY.parents[1]" in src
