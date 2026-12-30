# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from trtmc_benchmark.operations import operation_for_name
from trtmc_benchmark.task_adapters import resolve_task_case, supported_tasks
from trtmc_benchmark.types import BenchmarkError


@pytest.mark.parametrize("task,operation,observed", [
    ("audio_to_audio", "transform_audio", "input_audio_seconds"),
    ("audio_to_frame_features", "encode_audio_frames", "input_audio_seconds"),
    ("audio_to_speaker_embedding", "embed_speaker", "embedding_vectors"),
    ("context_question_answering", "answer_context", "output_tokens"),
    ("protein_text_to_text", "generate_protein_text", "output_tokens"),
    ("text_encoder_decoder_hidden_states", "encode_decode_states", "encoded_pairs"),
])
def test_audio_and_text_tasks_have_an_operation_and_its_rate(task, operation, observed):
    assert task in supported_tasks()
    resolved_operation = operation_for_name(operation)
    assert resolved_operation.rate_metrics[0].observation_field == observed


def test_audio_to_audio_reads_a_clip_or_synthesizes_one(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "speech.wav").write_bytes(b"fixture")
    speech = resolve_task_case(
        "audio_to_audio",
        {"test_input_audio": "data/speech.wav", "source_frames": 149333, "relative_l2_max": 0.1},
        tmp_path,
    )
    assert speech.operation == "transform_audio"
    assert speech.request == {"audio_path": str(tmp_path / "data" / "speech.wav"), "max_samples": 149333}
    isolated = resolve_task_case("audio_to_audio", {"sample_rate": 48000, "samples": 384000}, tmp_path)
    assert isolated.request == {"synthetic_samples": 384000, "sample_rate": 48000}
    sweep = resolve_task_case("audio_to_audio", {"sweep_frames": 3199, "sample_rate": 24000}, tmp_path)
    assert sweep.request == {"synthetic_samples": 3199, "sample_rate": 24000}
    with pytest.raises(BenchmarkError):
        resolve_task_case("audio_to_audio", {"name": "no-input"}, tmp_path)
    with pytest.raises(BenchmarkError):
        resolve_task_case("audio_to_audio", {"samples": 0, "sample_rate": 16000}, tmp_path)


def test_frame_features_synthesize_the_e2e_signal_length(tmp_path):
    chirp = resolve_task_case("audio_to_frame_features", {"signal": "chirp", "seed": 7}, tmp_path)
    assert (chirp.operation, chirp.request) == (
        "encode_audio_frames", {"synthetic_samples": 16000, "sample_rate": 16000})


def test_speaker_embedding_times_every_clip(tmp_path):
    for name in ("a.wav", "b.wav"):
        (tmp_path / name).write_bytes(b"fixture")
    case = {"clips": [{"path": "a.wav", "max_samples": 48000}, {"path": "b.wav"}], "atol": 0.05}
    resolved = resolve_task_case("audio_to_speaker_embedding", case, tmp_path)
    assert resolved.request == {"clips": [
        {"audio_path": str(tmp_path / "a.wav"), "max_samples": 48000},
        {"audio_path": str(tmp_path / "b.wav")},
    ]}
    single = resolve_task_case("audio_to_speaker_embedding", {"audio_path": "a.wav"}, tmp_path)
    assert single.request == {"clips": [{"audio_path": str(tmp_path / "a.wav")}]}
    with pytest.raises(BenchmarkError):
        resolve_task_case("audio_to_speaker_embedding", {"clips": []}, tmp_path)


def test_context_question_answering_reads_inline_or_file_context(tmp_path):
    rag = resolve_task_case(
        "context_question_answering",
        {"context": "Paris is in France.", "question": "Where is Paris?", "max_new_tokens": 16},
        tmp_path,
    )
    assert rag.operation == "answer_context"
    assert rag.request == {"question": "Where is Paris?", "context": "Paris is in France.",
                           "max_new_tokens": 16}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "table.json").write_text('{"columns": ["City"]}', encoding="utf-8")
    table = resolve_task_case(
        "context_question_answering",
        {"context_file": "table.json", "prompt": "Which city?", "expected_answer": "Paris"},
        tmp_path,
    )
    assert table.request == {"question": "Which city?", "context": '{"columns": ["City"]}'}
    with pytest.raises(BenchmarkError):
        resolve_task_case("context_question_answering", {"question": "Where?"}, tmp_path)
    with pytest.raises(BenchmarkError):
        resolve_task_case(
            "context_question_answering",
            {"question": "Where?", "context": "x", "context_file": "table.json"},
            tmp_path,
        )


def test_protein_text_adds_the_e2e_placeholder_structure(tmp_path):
    case = {"amino_acids": "MKV", "prompt": "Function?", "max_new_tokens": 48, "structure": False}
    plain = resolve_task_case("protein_text_to_text", case, tmp_path)
    assert plain.operation == "generate_protein_text"
    assert plain.request == {"amino_acids": "MKV", "prompt": "Function?", "max_new_tokens": 48}
    structured = resolve_task_case("protein_text_to_text", {**case, "structure": True}, tmp_path)
    assert structured.request["structure_encoding"] == "foldseek-3di"
    assert structured.request["structure_tokens"] == "###"
    with pytest.raises(BenchmarkError):
        resolve_task_case("protein_text_to_text", {"amino_acids": "MKV"}, tmp_path)


def test_encoder_decoder_states_read_the_case_fixture(tmp_path):
    (tmp_path / "data").mkdir()
    inputs = {"source": {"token_ids": [5, 6], "attention_mask": [1, 0]}, "decoder": {"token_ids": [2]}}
    (tmp_path / "data" / "nllb-case.json").write_text(json.dumps(inputs), encoding="utf-8")
    resolved = resolve_task_case("text_encoder_decoder_hidden_states", {"name": "nllb-case"}, tmp_path)
    assert resolved.operation == "encode_decode_states"
    assert resolved.request == inputs
    inline = resolve_task_case("text_encoder_decoder_hidden_states", {"name": "x", **inputs}, tmp_path)
    assert inline.request == inputs
    with pytest.raises(BenchmarkError):
        resolve_task_case("text_encoder_decoder_hidden_states", {"name": "missing"}, tmp_path)
    with pytest.raises(BenchmarkError):
        resolve_task_case(
            "text_encoder_decoder_hidden_states",
            {"name": "x", "source": {"token_ids": [1], "attention_mask": [1, 0]}, "decoder": {"token_ids": [2]}},
            tmp_path,
        )
