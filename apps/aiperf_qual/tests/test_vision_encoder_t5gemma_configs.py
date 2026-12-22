# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)})


def test_vision_encoder_and_t5gemma_configs_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    for prof, adp in (
        ("data2vec-vision-base", "families/data2vec_vision/reference/adapter.py"),
        ("imagegpt-small", "families/imagegpt/reference/adapter.py"),
    ):
        m = resolve_model(prof, env)
        assert m["reference"]["adapter"] == adp
        assert m["absolute"][0]["metric"] == "vector_parity"
        assert m["absolute"][0]["gate"]["field"] == "last_hidden_state"

    for prof, adp, inp in (
        ("bamba-9b-token-features", "families/bamba/reference/adapter.py", "families/bamba/reference/inputs.py"),
        ("bert-generation-tiny", "families/bert_generation/reference/adapter.py", "families/bert_generation/reference/inputs.py"),
    ):
        m = resolve_model(prof, env)
        assert m["reference"]["adapter"] == adp
        assert m["absolute"][0]["suite_definition"]["source"]["module"] == inp

    t5 = resolve_model("t5gemma-2-1b-1b", env)
    assert t5["reference"]["adapter"] == "families/t5gemma2/reference/adapter.py"
    assert t5["reference"]["mode"] == "eager"
