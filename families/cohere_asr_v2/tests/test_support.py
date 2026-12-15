# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free CPU unit tests for Cohere ASR v2 checkpoint identity and support."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from families.cohere_asr_v2.support import describe
from families.cohere_asr_v2.tests import test_e2e
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

_COHERE_V2 = {
    "architectures": ["CohereAsrV2ForConditionalGeneration"],
    "model_type": "cohere_asr_v2",
    "tie_word_embeddings": True,
    "vocab_size": 16384,
    "encoder_config": {"model_type": "cohere_asr_v2_encoder"},
    "decoder_config": {"model_type": "cohere_asr_v2_decoder"},
}


def test_support_claims_cohere_asr_v2() -> None:
    support = describe(ModelMetadata(config=_COHERE_V2, model_index={}))
    assert support is not None
    assert support.default_task == "speech_transcription"
    assert support.default_precision == "bf16"
    assert support.tasks == ("speech_transcription",)

    family, resolved = resolve_family(ModelMetadata(config=_COHERE_V2, model_index={}))
    assert family == "cohere_asr_v2"
    assert resolved.default_task == "speech_transcription"


def test_support_rejects_other_architectures() -> None:
    wrong_arch = {**_COHERE_V2, "architectures": ["CohereAsrForConditionalGeneration"]}
    assert describe(ModelMetadata(config=wrong_arch, model_index={})) is None

    wrong_type = {**_COHERE_V2, "model_type": "cohere_asr"}
    assert describe(ModelMetadata(config=wrong_type, model_index={})) is None

    missing_sub = {
        "model_type": "cohere_asr_v2",
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
    }
    assert describe(ModelMetadata(config=missing_sub, model_index={})) is None
    assert describe(ModelMetadata(config={}, model_index={})) is None


def test_e2e_selector_rejects_disjoint_case_pair() -> None:
    assert test_e2e.MANIFEST["name"] not in test_e2e.CASES

    def _fake_request(models: list[str], testcases: list[str]) -> SimpleNamespace:
        opts = {
            "--e2e-model": models,
            "--e2e-models-file": None,
            "--e2e-testcase": testcases,
        }
        return SimpleNamespace(
            config=SimpleNamespace(getoption=lambda key: opts[key]),
            session=SimpleNamespace(items=[]),
        )

    # Disjoint case selector must fail rather than run the second case.
    with pytest.raises(pytest.fail.Exception, match="does not own any selected testcase"):
        test_e2e._select(
            _fake_request(
                ["cohere-transcribe-2.0-en-verbatim"],
                ["cohere-transcribe-2.0-auto-clean"],
            ),
            "cohere-transcribe-2.0-auto-clean",
        )

    # Manifest selector + testcase selector accepts the matching case.
    test_e2e._select(
        _fake_request(["cohere-transcribe-2.0"], ["cohere-transcribe-2.0-auto-clean"]),
        "cohere-transcribe-2.0-auto-clean",
    )

    # Deselecting the requested case via -k must fail rather than skip every collected item.
    fake_item = SimpleNamespace(
        originalname="test_e2e",
        name="test_e2e[cohere-transcribe-2.0-en-verbatim]",
        callspec=SimpleNamespace(params={"case_name": "cohere-transcribe-2.0-en-verbatim"}),
    )
    req_deselected = _fake_request(["cohere-transcribe-2.0"], ["cohere-transcribe-2.0-auto-clean"])
    req_deselected.session.items = [fake_item]
    with pytest.raises(pytest.fail.Exception, match="deselected during collection"):
        test_e2e._select(req_deselected, "cohere-transcribe-2.0-en-verbatim")
