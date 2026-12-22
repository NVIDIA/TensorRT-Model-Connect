# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)})


def test_tail_reference_adapter_configs_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    doge = resolve_model("doge-320m-original-features", env)
    assert doge["reference"]["adapter"] == "families/doge/reference/adapter.py"
    assert doge["reference"]["requirements"] == "families/doge/requirements.txt"
    assert doge["reference"]["trust_remote_code"] is True
    assert doge["absolute"][0]["suite_definition"]["source"]["module"] == "families/doge/reference/inputs.py"
    assert doge["performance"]["suite"]["source"]["module"] == "families/doge/reference/inputs.py"

    vmt = resolve_model("videomt-dinov2-small-ytvis2019", env)
    assert vmt["reference"]["adapter"] == "families/videomt/reference/adapter.py"
    assert vmt["reference"]["requirements"] == "families/videomt/requirements.txt"
    assert vmt["absolute"][0]["gate"]["checker"] == "families.videomt.reference.validation:check_mask_agreement"

    radio = resolve_model("c-radio-vith16", env)
    assert radio["reference"]["adapter"] == "families/radio/reference/adapter.py"
    assert radio["reference"]["trust_remote_code"] is True
    assert radio["absolute"][0]["suite_definition"]["letterbox"] == {"image": [432, 432]}
    assert radio["absolute"][0]["gate"]["checker"] == "families.radio.reference.validation:check_radio_features"

    kand = resolve_model("kandinsky-s2v-clip-token-features", env)
    assert kand["reference"]["adapter"] == "families/kandinsky_s2v/reference/adapter.py"
    assert kand["absolute"][0]["suite_definition"]["source"]["module"] == "families/kandinsky_s2v/reference/inputs.py"

    kol = resolve_model("kolors-chatglm-token-features", env)
    assert kol["reference"]["adapter"] == "families/kolors/reference/adapter.py"
    assert kol["reference"]["requirements"] == "families/kolors/requirements.txt"
    assert kol["absolute"][0]["suite_definition"]["source"]["module"] == "families/kolors/reference/inputs.py"
