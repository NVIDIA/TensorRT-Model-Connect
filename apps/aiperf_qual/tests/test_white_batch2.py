# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model
from trtmc_perf_serving.backends.reference import text

REPO = Path(__file__).resolve().parents[3]

_REQUIREMENTS_PROFILES = {
    "biogpt": "families/biogpt/requirements.txt",
    "deepseek-v4-flash-0731": "families/deepseek_v4/requirements.txt",
    "diffusiongemma-26b-a4b-fp32-512": "families/diffusion_gemma/requirements.txt",
    "exaone4-32b": "families/exaone4/requirements.txt",
    "fastspeech2-conformer-fp32": "families/fastspeech2_conformer/requirements.txt",
    "granite-vision-4.1-4b": "families/granite4_vision/requirements.txt",
    "higgs-tts-2-3b-base": "families/higgs_audio_v2/requirements.txt",
    "hrm-text-1b": "families/hrm_text/requirements.txt",
    "pp-ocrv6-medium-rec-fp32": "families/pp_ocrv6_rec/requirements.txt",
}


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)})


def test_batch2_family_requirements_profiles_bind_existing_requirements_files(tmp_path):
    env = _env(tmp_path)
    for profile, expected_req in _REQUIREMENTS_PROFILES.items():
        resolved = resolve_model(profile, env)
        assert (resolved.get("reference") or {}).get("requirements") == expected_req
        assert (REPO / expected_req).is_file()


def test_batch2_vlm_and_ctc_asr_profiles_match_family_request_contracts(tmp_path):
    env = _env(tmp_path)

    data2vec = resolve_model("data2vec-audio-base-960h", env)
    assert data2vec["absolute"][0]["suite_definition"]["request"] == {}

    git_suite = resolve_model("git-base", env)["absolute"][0]["suite_definition"]
    assert git_suite["request"]["max_new_tokens"] == 32
    assert git_suite["request"]["use_chat_template"] is False
    assert "enable_thinking" not in git_suite["request"]

    instructblip_suite = resolve_model("instructblip-flan-t5-xl", env)["absolute"][0]["suite_definition"]
    assert instructblip_suite["request"]["use_chat_template"] is False
    assert "enable_thinking" not in instructblip_suite["request"]

    idefics2_suite = resolve_model("idefics2-8b", env)["absolute"][0]["suite_definition"]
    assert idefics2_suite["letterbox"] == {"image": [378, 378]}
    assert idefics2_suite["request"]["temperature"] == 1.0
    assert idefics2_suite["request"]["use_chat_template"] is False

    kosmos2_suite = resolve_model("kosmos-2-patch14-224", env)["absolute"][0]["suite_definition"]
    assert kosmos2_suite["request"]["temperature"] == 1.0
    assert kosmos2_suite["request"]["use_chat_template"] is False

    idefics = resolve_model("idefics-80b-instruct", env)["absolute"][0]["suite_definition"]["request"]
    assert idefics == {"max_new_tokens": 16, "do_sample": False}

    dsvl_13 = resolve_model("deepseek-vl-1.3b-chat", env)["absolute"][0]["suite_definition"]["request"]
    assert dsvl_13 == {"max_new_tokens": 128, "temperature": 0.0}

    dsvl_7 = resolve_model("deepseek-vl-7b-chat", env)["absolute"][0]["suite_definition"]["request"]
    assert dsvl_7 == {"max_new_tokens": 32, "temperature": 0.0}

    glm41 = resolve_model("glm4.1v-9b-thinking", env)["absolute"][0]["suite_definition"]
    assert glm41["letterbox"] == {"image": [224, 224]}
    assert glm41["request"]["temperature"] == 1.0
    assert glm41["request"]["enable_thinking"] is True

    glm45 = resolve_model("glm4.5v", env)["absolute"][0]["suite_definition"]
    assert glm45["letterbox"] == {"image": [224, 224]}
    assert glm45["request"]["max_new_tokens"] == 8
    assert glm45["request"]["temperature"] == 1.0
    assert glm45["request"]["enable_thinking"] is True


def test_text_generation_respects_explicit_use_chat_template_false_for_vlm_requests(monkeypatch, tmp_path):
    called: list[str] = []

    class _FakeProc:
        chat_template = "{{ messages }}"
        tokenizer = SimpleNamespace(chat_template="{{ messages }}")

        def apply_chat_template(self, *a, **k):
            called.append("chat")
            return {"input_ids": torch.tensor([[1]]), "attention_mask": torch.tensor([[1]])}

        def __call__(self, *, text, images, return_tensors):
            called.append(f"raw:{text}")
            return {"input_ids": torch.tensor([[1]]), "attention_mask": torch.tensor([[1]])}

    monkeypatch.setattr(text, "load_image", lambda path: "fake-img")
    gen = object.__new__(text.TextGeneration)
    gen.processor = _FakeProc()
    gen.tokenizer = gen.processor.tokenizer
    gen.encoder_decoder = False

    gen._inputs({"prompt": "Read it", "image_path": str(tmp_path / "x.png"), "use_chat_template": False})
    gen._inputs({"prompt": "Read it", "image_path": str(tmp_path / "x.png")})
    assert called == ["raw:Read it", "chat"]


def test_text_generation_retries_with_image_token_when_raw_vlm_processor_rejects_missing_placeholder(
    monkeypatch, tmp_path
):
    seen: list[str] = []

    class _FakeIdefics2Proc:
        image_token = "<image>"
        chat_template = "{{ messages }}"
        tokenizer = SimpleNamespace(chat_template="{{ messages }}")

        def __call__(self, *, text, images, return_tensors):
            seen.append(text)
            if "<image>" not in text:
                raise ValueError("The number of images in the text [0] and images [1] should be the same.")
            return {"input_ids": torch.tensor([[1, 32001, 2]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    monkeypatch.setattr(text, "load_image", lambda path: "fake-img")
    gen = object.__new__(text.TextGeneration)
    gen.processor = _FakeIdefics2Proc()
    gen.tokenizer = gen.processor.tokenizer
    gen.config = SimpleNamespace(image_token_id=32001)
    gen.encoder_decoder = False

    out = gen._inputs({"prompt": "Read it", "image_path": str(tmp_path / "x.png"), "use_chat_template": False})
    assert seen == ["Read it", "<image>Read it"]
    assert int(out["input_ids"][0, 1]) == 32001
