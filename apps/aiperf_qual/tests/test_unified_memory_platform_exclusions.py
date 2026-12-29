# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for 128 GB unified-memory platform exclusions (DGX Spark and Jetson Thor)."""

from __future__ import annotations

from pathlib import Path

import yaml

from trtmc_aiperf_qual import selection

REPO = Path(__file__).resolve().parents[3]
PLATFORMS_DIR = REPO / "apps/aiperf_qual/config/platforms"

EXPECTED_NEW_EXCLUSIONS = (
    "idefics-80b-instruct",
    "glm-4.5-air",
    "pika-h3-flex",
    "llama-4-scout-17b-16e-instruct-bf16",
    "glm4.5v",
    "solar-open-100b",
    "deepseek-v4-flash-0731",
    "hunyuan-a13b",
    "qwen4-35b-a3b-bf16",
    "kimi-linear-48b-fp16",
    "flex-olmo-7x7b-1t",
    "hermes-4.3-36b",
    "exaone-4-5-33b-bf16",
    "cwm-32b-greedy",
    "glm-z1-32b-0414",
    "exaone4-32b",
    "qwen3-vl-30b-a3b-instruct",
    "north-mini-code-1.0-bf16",
    "ernie-4.5-vl-28b-a3b-thinking-ocr",
    "ernie-4.5-vl-28b-a3b-thinking-video",
    "hyperclovax-seed-think-14b",
    "lfm2.5-24b-a2b",
    "deepseek-v3.2",
    "mistral4-reap-89e-fp32",
    "mimo-v2-flash",
    "qwen3-next-bf16",
    "kolibri-1-fp16",
    "flint-bf16",
    "hermes-4.3-36b-fp8",
    "c4ai-command-r-v01",
    "laguna-xs-2",
    "glm-4.7-flash-bf16",
    "trinity-mini",
    "trinity-mini-fp8",
)

MUST_REMAIN_SELECTED = (
    "kandinsky-s2v-clip-token-features",
    "qwen36-27b",
    "qwen38-27b",
    "qwen38-27b-fp8",
    "qwen38-27b-nvfp4",
    "qwen4-35b-a3b-fp8",
    "diffusiongemma-26b-a4b-fp32-512",
    "diffusiongemma-26b-a4b-fp8-512",
    "lfm2.5-24b-a2b-bf16",
    "lfm2.5-24b-a2b-fp8",
    "aria-bf16",
    "hyperclovax-seed-think-14b-fp8",
)


def test_128gb_unified_memory_platform_exclusions_are_valid_and_precise() -> None:
    profiles = selection.catalog(REPO)
    all_names = {p.name for p in profiles}
    minimax_m3 = next(p for p in profiles if p.name == "minimax-m3.1-flash-bf16")
    assert minimax_m3.excluded is not None and minimax_m3.source == "config/exclusions.yaml"

    gb300 = yaml.safe_load((PLATFORMS_DIR / "gb300.yaml").read_text(encoding="utf-8"))
    assert gb300["models"]["exclude"] == []
    gb300_selected, _ = selection.select(gb300["models"], profiles, size_gib=lambda _p: None)
    gb300_selected_names = {p.name for p in gb300_selected}
    for heavy in EXPECTED_NEW_EXCLUSIONS:
        assert heavy in gb300_selected_names, f"{heavy} must remain selected on gb300.yaml"

    for platform_file in ("dgx-spark.yaml", "jetson-thor.yaml"):
        cfg = yaml.safe_load((PLATFORMS_DIR / platform_file).read_text(encoding="utf-8"))
        excluded_names = [entry["profile"] for entry in cfg["models"]["exclude"]]
        assert len(excluded_names) == len(set(excluded_names)), (
            f"duplicate entries in {platform_file}"
        )
        missing = [name for name in excluded_names if name not in all_names]
        assert not missing, f"{platform_file} references unknown profiles: {missing}"

        selected, excluded = selection.select(cfg["models"], profiles, size_gib=lambda _p: None)
        selected_names = {p.name for p in selected}
        excluded_by_name = {item["profile"]: item for item in excluded}

        for heavy in EXPECTED_NEW_EXCLUSIONS:
            assert heavy in excluded_by_name, f"{heavy} must be excluded on {platform_file}"
            assert excluded_by_name[heavy]["source"] != "config/exclusions.yaml", (
                f"{heavy} must be excluded by {platform_file}, not globally"
            )
        for keep in MUST_REMAIN_SELECTED:
            assert keep in selected_names, f"{keep} must remain selected on {platform_file}"
