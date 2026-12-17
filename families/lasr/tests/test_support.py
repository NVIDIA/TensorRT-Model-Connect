# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checkpoint identity and Task discovery tests for LASR CTC."""

from families.lasr.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_model_type_offers_speech_transcription():
    support = describe(ModelMetadata(config={"model_type": "lasr_ctc"}, model_index={}))
    assert support is not None
    assert support.tasks == ("speech_transcription",)
    assert support.default_task == "speech_transcription"


def test_model_type_with_explicit_architecture_resolves():
    support = describe(
        ModelMetadata(config={"model_type": "lasr_ctc", "architectures": ["LasrForCTC"]}, model_index={})
    )
    assert support is not None
    assert support.default_task == "speech_transcription"


def test_architecture_only_without_model_type_is_not_claimed():
    # Discovery matches config.resolve, which requires model_type == "lasr_ctc".
    assert describe(ModelMetadata(config={"architectures": ["LasrForCTC"]}, model_index={})) is None
    assert describe(
        ModelMetadata(config={"model_type": "lasr_ctc", "architectures": ["Wav2Vec2ForCTC"]}, model_index={})
    ) is None


def test_default_precision_matches_checkpoint_dtype():
    support = describe(ModelMetadata(config={"model_type": "lasr_ctc"}, model_index={}))
    assert support is not None
    assert support.default_precision == "fp32"
    assert tuple(v.precision for v in support.variants) == ("fp32", "bf16")


def test_neighbouring_models_are_not_claimed():
    for model_type in ("lasr_encoder", "lasr", "parakeet_ctc", "granite_speech5_ctc", "wav2vec2"):
        assert describe(ModelMetadata(config={"model_type": model_type}, model_index={})) is None
    for architecture in ("LasrEncoder", "ParakeetForCTC", "GraniteSpeech5ForCTC", "Wav2Vec2ForCTC"):
        assert describe(ModelMetadata(config={"architectures": [architecture]}, model_index={})) is None


def test_manifest_cases_are_well_formed():
    import json
    from pathlib import Path

    test_root = Path(__file__).resolve().parent
    manifest_paths = sorted((test_root / "manifests").glob("*.json"))
    assert manifest_paths, "expected at least one LASR manifest"
    seen_cases = set()
    for path in manifest_paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == "lasr"
        assert manifest["task"] == "speech_transcription"
        assert manifest["hf_revision"] and manifest["precision"] in {"fp32", "bf16"}
        tp = manifest["tensor_parallel_size"]
        assert type(tp) is int and tp == 1
        for case in manifest["testcases"]:
            name = case["name"]
            assert isinstance(name, str) and name not in seen_cases
            seen_cases.add(name)
            assert ("checkpoint_audio" in case) ^ ("test_input_audio" in case)
            if "test_input_audio" in case:
                assert (test_root / case["test_input_audio"]).is_file()
