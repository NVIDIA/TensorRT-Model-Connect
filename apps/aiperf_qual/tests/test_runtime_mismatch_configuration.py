# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime-mismatch family adapter configuration tests."""

from pathlib import Path

from trtmc_aiperf_qual.config import Environment

REPOSITORY = Path(__file__).resolve().parents[3]


def test_runtime_mismatch_family_configs_wire_adapters():
    from trtmc_aiperf_qual import matrix, models

    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "qwen2.5-omni-7b-text-fp32": "families/qwen2_5_omni/reference/adapter.py",
        "qwen2.5-omni-7b-text": "families/qwen2_5_omni/reference/adapter.py",
        "qwen2.5-omni-7b-text-fp8": "families/qwen2_5_omni/reference/adapter.py",
        "moonshine-streaming-medium": "families/moonshine_streaming/reference/adapter.py",
        "clap-htsat-fused-text": "families/clap/reference/adapter.py",
        "vilt-b32-finetuned-vqa": "families/vilt/reference/adapter.py",
        "autoformer-tourism-monthly": "families/autoformer/reference/adapter.py",
    }
    for profile, adapter in expected.items():
        entry = matrix.row(env, profile)
        assert entry["executable"], (profile, entry["problem"])
        assert entry["native_path"] == adapter

    moon = models.resolve_model("moonshine-streaming-medium", env)
    assert moon["absolute"][0]["max_audio_seconds"] == 24.0
    assert moon["reference"]["options"]["max_samples"] == 384000

    vilt = models.resolve_model("vilt-b32-finetuned-vqa", env)
    assert vilt["absolute"][0]["suite"] == "vqa-parity"
    assert vilt["absolute"][0]["suite_definition"]["request"] == {"prompt": "What is in this image?"}

    autoformer = models.resolve_model("autoformer-tourism-monthly", env)
    window = autoformer["absolute"][0]["suite_definition"]["source"]["window"]
    assert window["context_length"] == 61 and window["prediction_length"] == 24
    assert autoformer["absolute"][0]["suite_definition"]["request"] == {
        "series_id": 0, "last_month": 12, "series_age": 73
    }
