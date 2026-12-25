# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.kandinsky.model import (
    _require_embedding_tables,
    _require_profile,
    _runtime_sampling,
    build,
)
from tensorrt_model_connect import BuildRequest


def test_scheduler_defaults_accept_omission_but_reject_wrong_explicit_type():
    required = {"thresholding": False}
    defaults = {"thresholding": False}
    _require_profile("DDIM", {}, required, defaults)
    _require_profile("DDIM", {"thresholding": False}, required, defaults)
    with pytest.raises(ValueError, match="thresholding"):
        _require_profile("DDIM", {"thresholding": 0}, required, defaults)


@pytest.mark.parametrize("change", [{"precision": "bf16"}, {"quantization": "nvfp4"}])
def test_unsupported_precision_is_rejected_before_loading_weights(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="kandinsky",
        task="text_to_image",
        precision="fp16",
    )
    with pytest.raises(ValueError, match="fp16 or FP32"):
        build(replace(request, **change), None)


@pytest.mark.parametrize("value", [0.0, -1.0, np.inf, np.nan])
def test_prior_rejects_invalid_normalization_before_engine_build(tmp_path, value):
    weights = tmp_path / "prior.safetensors"
    std = np.ones(768, dtype=np.float32)
    std[0] = value
    save_file({"clip_mean": np.zeros(768, dtype=np.float32), "clip_std": std}, weights)
    with pytest.raises(ValueError, match="prior normalization"):
        _runtime_sampling(weights, {"beta_start": 0.00085, "beta_end": 0.012})


def test_embedding_table_shape_is_checked_before_engine_build(tmp_path):
    weights = tmp_path / "text.safetensors"
    save_file({"token_embedding.weight": np.ones((4, 2), dtype=np.float32)}, weights)
    with pytest.raises(ValueError, match="token_embedding.weight"):
        _require_embedding_tables(weights, {"token_embedding.weight": (5, 2)})
    _require_embedding_tables(weights, {"token_embedding.weight": (4, 2)})


def test_prior_accepts_finite_positive_normalization(tmp_path):
    weights = tmp_path / "prior.safetensors"
    save_file({
        "clip_mean": np.zeros(768, dtype=np.float32),
        "clip_std": np.ones(768, dtype=np.float32),
    }, weights)
    sampling = _runtime_sampling(weights, {"beta_start": 0.00085, "beta_end": 0.012})
    assert sampling["embedding_mean"] == [0.0] * 768
    assert sampling["embedding_std"] == [1.0] * 768


def test_tokenizer_mismatch_is_fatal_in_optimized_python(tmp_path):
    script = """
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from families.kandinsky import tokenizer_assets
from families.kandinsky.tests import tokenizer_parity

class Reference:
    eos_token_id = 2
    pad_token_id = 1
    backend_tokenizer = SimpleNamespace(to_str=lambda: "{}")
    def __call__(self, *args, **kwargs):
        return SimpleNamespace(input_ids=[0, 2], attention_mask=[1, 1])

tokenizer_assets.load_tokenizers = lambda *_: (Reference(), Reference())
tokenizer_parity.PROMPTS = ("",)
tokenizer_parity.subprocess.run = lambda *_args, **_kwargs: SimpleNamespace(
    returncode=0, stderr="", stdout=json.dumps({
        "prior_ids": [0, 3], "prior_length": 2, "prior_eos": 1,
        "decoder_ids": [0, 2], "decoder_keep": [1, 1], "decoder_positions": [2, 3],
    }),
)
p = Path(sys.argv[1])
tokenizer_parity.compare_tokenizers(p, p, p, p)
"""
    result = subprocess.run(
        [sys.executable, "-O", "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert result.returncode != 0
    assert "AssertionError: ('prior_ids'" in result.stderr
