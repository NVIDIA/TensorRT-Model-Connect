# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniCPM-V 4.7, HunyuanOCR, and Cosmos-Predict2 qualification configuration tests."""

from pathlib import Path

from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_unblocked_vlm_ocr_and_cosmos2_profiles_are_selected_and_executable():
    from trtmc_aiperf_qual import matrix, models, selection
    from trtmc_aiperf_qual.config import with_platform

    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    for profile in (
        "minicpm-v-4.7-35b-a3b",
        "hunyuanocr-fp32",
        "hunyuanocr-bf16",
        "cosmos-predict2-2b-video2world",
    ):
        assert catalog[profile].excluded is None, (profile, catalog[profile].excluded)
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])

    mcpm = models.resolve_model("minicpm-v-4.7-35b-a3b", env)
    assert mcpm["reference"]["requirements"] == "families/minicpmv4_7/requirements.txt"
    for plat in ("dgx-spark", "jetson-thor"):
        plat_env = Environment(with_platform({"repo": str(REPOSITORY), "platform": plat}))
        _, exc = selection.machine_run_list(plat_env)
        assert any(item["profile"] == "minicpm-v-4.7-35b-a3b" for item in exc)

    hy = models.resolve_model("hunyuanocr-bf16", env)
    assert hy["reference"]["requirements"] == "families/hunyuan_vl/requirements.txt"
    assert hy["absolute"][0]["suite"] == "ocrbench-text"
    assert hy["absolute"][0]["suite_definition"]["request"]["prompt"] == "Extract all text from the image."

    cosmos = models.resolve_model("cosmos-predict2-2b-video2world", env)
    assert cosmos["reference"]["adapter"] == "families/cosmos2_video/reference/adapter.py"
    assert cosmos["catalog_request"]["guidance_scale"] == 3.0
