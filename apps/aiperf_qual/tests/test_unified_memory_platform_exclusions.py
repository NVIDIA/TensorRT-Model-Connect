# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for 128 GB unified-memory platform exclusions (DGX Spark and Jetson Thor)."""

from __future__ import annotations

from pathlib import Path

import yaml

from trtmc_aiperf_qual import selection

REPO = Path(__file__).resolve().parents[3]
PLATFORMS_DIR = REPO / "apps/aiperf_qual/config/platforms"


def test_128gb_unified_memory_platform_exclusions_are_valid_and_precise() -> None:
    profiles = selection.catalog(REPO)
    all_names = {p.name for p in profiles}

    spark = yaml.safe_load((PLATFORMS_DIR / "dgx-spark.yaml").read_text(encoding="utf-8"))
    thor = yaml.safe_load((PLATFORMS_DIR / "jetson-thor.yaml").read_text(encoding="utf-8"))
    gb300 = yaml.safe_load((PLATFORMS_DIR / "gb300.yaml").read_text(encoding="utf-8"))

    assert spark["models"]["exclude"] == thor["models"]["exclude"]
    assert gb300["models"]["exclude"] == []

    excluded_names = [entry["profile"] for entry in spark["models"]["exclude"]]
    assert len(excluded_names) == len(set(excluded_names)), "duplicate platform exclusion entries"
    missing = [name for name in excluded_names if name not in all_names]
    assert not missing, f"excluded profile(s) absent from ready catalog: {missing}"

    selected, excluded = selection.select(spark["models"], profiles, size_gib=lambda _p: None)
    selected_names = {p.name for p in selected}
    excluded_set = {item["profile"] for item in excluded}

    # Newly excluded oversized models are filtered out on 128 GB unified-memory platforms.
    for heavy in (
        "idefics-80b-instruct",
        "minimax-m3.1-flash-bf16",
        "llama-4-scout-17b-16e-instruct-bf16",
        "glm4.5v",
        "solar-open-100b",
        "deepseek-v4-flash-0731",
        "qwen4-35b-a3b-bf16",
        "qwen4-35b-a3b-fp8",
        "exaone-4-5-33b-bf16",
        "hyperclovax-seed-think-14b",
        "qwen38-27b",
        "lfm2.5-24b-a2b",
    ):
        assert heavy in excluded_set

    # Smaller quantized variants and encoder-only profiles remain included.
    for keep in (
        "kandinsky-s2v-clip-token-features",
        "qwen38-27b-fp8",
        "qwen38-27b-nvfp4",
        "lfm2.5-24b-a2b-bf16",
        "lfm2.5-24b-a2b-fp8",
    ):
        assert keep in selected_names
