# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from trtmc_benchmark.operations import operation_for_name
from trtmc_benchmark.task_adapters import resolve_task_case, supported_tasks
from trtmc_benchmark.types import BenchmarkError


@pytest.mark.parametrize("task,operation,observed", [
    ("audio_diffusion_generation", "generate_audio", "output_audio_seconds"),
    ("audio_features", "extract_audio_features", "input_audio_seconds"),
    ("audio_video_text_embedding", "embed_audio_video", "embedding_vectors"),
    ("conditional_time_series_forecast", "solve", "windows"),
    ("keypoint_detection", "detect_points", "detected_images"),
    ("multi_vector_retrieval", "embed_multi_vector", "embedding_vectors"),
])
def test_existing_runtime_tasks_have_an_operation_and_its_rate(task, operation, observed):
    assert task in supported_tasks()
    resolved_operation = operation_for_name(operation)
    assert resolved_operation.rate_metrics[0].observation_field == observed


def test_audio_diffusion_times_the_first_e2e_request(tmp_path):
    case = {
        "name": "audioldm2",
        "prompts": ["A dog is barking.", "Rain."],
        "negative_prompts": ["", "speech and traffic"],
        "steps": [2, 1],
        "guidance_scales": [3.5, 4.0],
        "seeds": [437, 438],
    }
    resolved = resolve_task_case("audio_diffusion_generation", case, tmp_path)
    assert resolved.operation == "generate_audio"
    assert (resolved.measurement.warmup, resolved.measurement.iterations) == (1, 10)
    assert resolved.request == {
        "prompt": "A dog is barking.",
        "negative_prompt": "",
        "num_steps": 2,
        "guidance_scale": 3.5,
        "seed": 437,
    }
    scalar = resolve_task_case(
        "audio_diffusion_generation", {"prompt": "Rain.", "num_steps": 4, "duration_seconds": 2.5}, tmp_path
    )
    assert scalar.request == {"prompt": "Rain.", "num_steps": 4, "duration_seconds": 2.5}
    with pytest.raises(BenchmarkError):
        resolve_task_case("audio_diffusion_generation", {"prompts": ["a"], "steps": []}, tmp_path)


def test_audio_features_read_one_wav(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "speech.wav").write_bytes(b"fixture")
    resolved = resolve_task_case("audio_features", {"audio": "speech.wav"}, tmp_path)
    assert resolved.operation == "extract_audio_features"
    assert resolved.request == {"audio_path": str(tmp_path / "data" / "speech.wav")}
    with pytest.raises(BenchmarkError, match="audio"):
        resolve_task_case("audio_features", {"sample_rate": 48000, "samples": 96000}, tmp_path)


def test_audio_video_embedding_uses_media_when_named_else_text(tmp_path):
    for name in ("speech.wav", "a.png", "b.png"):
        (tmp_path / name).write_bytes(b"fixture")
    text = resolve_task_case("audio_video_text_embedding", {"texts": ["A car.", "Rain."]}, tmp_path)
    assert text.request == {"text": "A car."}
    media = resolve_task_case(
        "audio_video_text_embedding",
        {"audio_path": "speech.wav", "frame_paths": ["a.png", "b.png"], "texts": ["A car."]},
        tmp_path,
    )
    assert media.request == {
        "audio_path": str(tmp_path / "speech.wav"),
        "frame_paths": [str(tmp_path / "a.png"), str(tmp_path / "b.png")],
    }
    single = resolve_task_case(
        "audio_video_text_embedding", {"audio_path": "speech.wav", "image_path": "a.png"}, tmp_path
    )
    assert single.request["frame_paths"] == [str(tmp_path / "a.png")]
    with pytest.raises(BenchmarkError):
        resolve_task_case("audio_video_text_embedding", {"name": "no-inputs"}, tmp_path)


def test_conditional_forecast_reads_inline_or_cli_request_file(tmp_path):
    inputs = {
        "past_values": [1.0, 2.0],
        "past_time_features": [[0.0], [1.0]],
        "future_time_features": [[2.0]],
        "static_categorical_features": [3],
    }
    inline = resolve_task_case("conditional_time_series_forecast", {"inputs": inputs}, tmp_path)
    assert inline.operation == "solve"
    assert inline.request == inputs
    (tmp_path / "request.json").write_text(json.dumps(inputs))
    from_file = resolve_task_case("conditional_time_series_forecast", {"input_path": "request.json"}, tmp_path)
    assert from_file.request == inputs
    with pytest.raises(BenchmarkError, match="future_time_features"):
        resolve_task_case(
            "conditional_time_series_forecast",
            {"past_values": [1.0], "past_time_features": [[0.0]]},
            tmp_path,
        )
    (tmp_path / "bad.json").write_text(json.dumps({**inputs, "frequency": 12}))
    with pytest.raises(BenchmarkError, match="unknown"):
        resolve_task_case("conditional_time_series_forecast", {"input_path": "bad.json"}, tmp_path)


def test_keypoint_detection_reads_an_image_and_optional_regions(tmp_path):
    (tmp_path / "person.jpg").write_bytes(b"fixture")
    resolved = resolve_task_case("keypoint_detection", {"test_image": "person.jpg"}, tmp_path)
    assert resolved.operation == "detect_points"
    assert resolved.request == {"image_path": str(tmp_path / "person.jpg")}
    regions = resolve_task_case(
        "keypoint_detection", {"image": "person.jpg", "regions": [[0, 0, 10, 20]]}, tmp_path
    )
    assert regions.request["regions"] == [[0, 0, 10, 20]]
    with pytest.raises(BenchmarkError):
        resolve_task_case("keypoint_detection", {"image": "person.jpg", "regions": [[0, 0]]}, tmp_path)


def test_multi_vector_retrieval_prefers_the_document_image(tmp_path):
    (tmp_path / "page.jpeg").write_bytes(b"fixture")
    document = resolve_task_case(
        "multi_vector_retrieval", {"test_image": "page.jpeg", "query": "a chart"}, tmp_path
    )
    assert document.operation == "embed_multi_vector"
    assert document.request == {"image_path": str(tmp_path / "page.jpeg")}
    query = resolve_task_case("multi_vector_retrieval", {"queries": ["a chart", "a cat"]}, tmp_path)
    assert query.request == {"query": "a chart"}
    with pytest.raises(BenchmarkError):
        resolve_task_case("multi_vector_retrieval", {"name": "no-inputs"}, tmp_path)
