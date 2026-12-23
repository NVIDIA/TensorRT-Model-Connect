# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile and adapter contract tests for DePlot, Higgs TTS 2, Dia dialogue, Nemotron diarization 16 kHz,
UMT5 sequence limit, Fuyu, Granite Vision 384x384, and list-valued testcase controls."""

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model
from trtmc_benchmark.task_adapters import _text_controls

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment(
        {"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)}
    )


def test_text_controls_accepts_list_valued_per_prompt_controls() -> None:
    controls = _text_controls({"max_new_tokens": [32, 64], "seed": [7, 8]}, include_defaults=True)
    assert controls["max_new_tokens"] == 32
    assert controls["seed"] == 7


def test_final_smoke_tail_profiles_resolve(tmp_path: Path) -> None:
    env = _env(tmp_path)

    deplot = resolve_model("deplot", env)
    assert deplot["reference"]["adapter"] == "families/deplot/reference/adapter.py"
    assert deplot["absolute"][0]["suite"] == "deplot-chart-table-parity"
    assert (
        deplot["absolute"][0]["gate"]["checker"]
        == "families.deplot.reference.validation:check_deplot_table_parity"
    )

    higgs = resolve_model("higgs-tts-2-3b-base", env)
    assert higgs["reference"]["adapter"] == "families/higgs_audio_v2/reference/adapter.py"

    dia = resolve_model("dia-1.6b-0626", env)
    assert dia["supplementary"] == []
    assert dia["absolute"][0]["suite"] == "dia-dialogue-waveform-parity"
    assert (
        dia["absolute"][0]["gate"]["checker"]
        == "families.dia.reference.validation:check_dia_waveform_parity"
    )

    diar = resolve_model("nemotron-3-diarization", env)
    assert diar["absolute"][0]["suite_definition"]["source"]["audio_sample_rate"] == 16000
    assert diar["absolute"][0]["suite_definition"]["request"] == {}

    fuyu = resolve_model("fuyu-8b-bf16", env)
    req = fuyu["absolute"][0]["suite_definition"]["request"]
    assert "temperature" not in req and "top_k" not in req

    granite = resolve_model("granite-vision-4.1-4b", env)
    assert granite["absolute"][0]["suite_definition"]["letterbox"] == {"image": [384, 384]}

    umt5 = resolve_model("umt5-small-mic", env)
    assert umt5["reference"]["options"]["max_sequence_length"] == 512
