# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from trtmc_benchmark.operations import operation_for_name
from trtmc_benchmark.task_adapters import resolve_task_case, supported_tasks
from trtmc_benchmark.types import BenchmarkError


@pytest.mark.parametrize("task,operation,observed", [
    ("class_id_to_image", "generate_image", "generated_images"),
    ("embedding_to_image", "generate_image", "generated_images"),
    ("video_text_to_future_video", "generate_image", "generated_images"),
    ("audio_image_text_to_video", "generate_image", "generated_images"),
    ("text_to_mesh", "generate_mesh", "generated_meshes"),
    ("text_video_to_temporal_span", "ground_video", "grounded_queries"),
])
def test_generation_tasks_have_an_operation_and_its_rate(task, operation, observed):
    assert task in supported_tasks()
    resolved_rates, _ = operation_for_name(operation).metrics_for_request(
        {"media_type": "image"})
    assert resolved_rates[0].observation_field == observed


def test_class_id_image_keeps_the_label_and_seed_but_not_reference_metadata(tmp_path):
    case = {"name": "seeded", "class_id": 207, "seed": 7, "replay": False,
            "max_abs_pixel_error": 0.03, "min_psnr_db": 50.0}
    resolved = resolve_task_case("class_id_to_image", case, tmp_path)
    assert resolved.operation == "generate_image"
    assert resolved.request == {"class_id": 207, "seed": 7, "media_type": "image",
                                "batch_size": 1}
    for bad in (-1, True, "207"):
        with pytest.raises(BenchmarkError):
            resolve_task_case("class_id_to_image", {"class_id": bad}, tmp_path)


def test_embedding_image_synthesizes_the_e2e_embedding_from_its_phase(tmp_path):
    case = {"embedding_phase": 1.7, "negative": True, "num_steps": 3, "guidance_scale": 4.0,
            "seed": 13, "replay": True}
    request = resolve_task_case("embedding_to_image", case, tmp_path).request
    assert len(request["embedding"]) == len(request["negative_embedding"]) == 1280
    assert request["embedding"][1] == pytest.approx(0.5 * math.sin(0.013 + 1.7))
    assert request["negative_embedding"][1] == pytest.approx(0.3 * math.cos(0.021))
    assert {key: request[key] for key in ("num_steps", "guidance_scale", "seed", "media_type")} == {
        "num_steps": 3, "guidance_scale": 4.0, "seed": 13, "media_type": "image"}
    plain = resolve_task_case("embedding_to_image", {"embedding_phase": 0.1, "negative": False},
                              tmp_path).request
    assert "negative_embedding" not in plain
    (tmp_path / "embedding.f32").write_bytes(b"\0" * 16)
    explicit = resolve_task_case("embedding_to_image", {"embedding_path": "embedding.f32"},
                                 tmp_path).request
    assert explicit["embedding_path"] == str(tmp_path / "embedding.f32")
    with pytest.raises(BenchmarkError):
        resolve_task_case("embedding_to_image", {"seed": 1}, tmp_path)
    with pytest.raises(BenchmarkError):
        resolve_task_case("embedding_to_image", {"embedding": [1.0, float("nan")]}, tmp_path)


def test_avatar_video_names_its_portrait_audio_and_controls(tmp_path):
    for name in ("portrait.png", "speech.wav"):
        (tmp_path / name).write_bytes(b"fixture")
    case = {"image": "portrait.png", "audio": "speech.wav", "prompt": "a speaker", "seed": 42,
            "num_steps": 8, "guidance_scale": 1.0, "fps": 25.0, "video_psnr_min_db": 26.0}
    resolved = resolve_task_case("audio_image_text_to_video", case, tmp_path)
    assert resolved.operation == "generate_image"
    assert resolved.request == {
        "prompt": "a speaker", "image_path": str(tmp_path / "portrait.png"),
        "audio_path": str(tmp_path / "speech.wav"), "seed": 42, "num_steps": 8,
        "guidance_scale": 1.0, "fps": 25.0, "media_type": "video", "batch_size": 1}
    with pytest.raises(BenchmarkError):
        resolve_task_case("audio_image_text_to_video", {"image": "portrait.png", "prompt": "x"},
                          tmp_path)


def test_future_video_requires_a_history_clip(tmp_path):
    (tmp_path / "frame.png").write_bytes(b"fixture")
    case = {"prompt": "a red car", "seed": 42, "num_steps": 50, "guidance_scale": 5.0}
    with pytest.raises(BenchmarkError, match="frame_paths or image_path"):
        resolve_task_case("video_text_to_future_video", case, tmp_path)
    still = resolve_task_case("video_text_to_future_video", {**case, "image_path": "frame.png"},
                              tmp_path).request
    assert still["image_path"] == str(tmp_path / "frame.png")
    assert (still["num_frames"], still["media_type"], still["num_steps"]) == (33, "video", 50)
    clip = resolve_task_case("video_text_to_future_video",
                             {**case, "frame_paths": ["frame.png", "frame.png"]}, tmp_path).request
    assert clip["frame_paths"] == [str(tmp_path / "frame.png")] * 2 and "num_frames" not in clip


def test_mesh_keeps_declared_controls_only(tmp_path):
    case = {"prompt": "a red wooden chair", "seed": 42, "steps": 8, "guidance_scale": 4.0,
            "max_vertex_distance": 0.004}
    resolved = resolve_task_case("text_to_mesh", case, tmp_path)
    assert resolved.operation == "generate_mesh"
    assert resolved.request == {"prompt": "a red wooden chair", "seed": 42, "guidance_scale": 4.0}


def test_temporal_span_times_the_first_query_over_a_sampled_clip(tmp_path):
    (tmp_path / "frame.png").write_bytes(b"fixture")
    queries = ["a person is sitting on a bed.", "someone stands next to a doorway"]
    with pytest.raises(BenchmarkError, match="frame_paths or image_path"):
        resolve_task_case("text_video_to_temporal_span", {"queries": queries}, tmp_path)
    request = resolve_task_case("text_video_to_temporal_span",
                                {"queries": queries, "image_path": "frame.png"}, tmp_path).request
    assert request == {"image_path": str(tmp_path / "frame.png"), "num_frames": 48,
                       "query": queries[0], "duration_seconds": 16.0}
    explicit = resolve_task_case(
        "text_video_to_temporal_span",
        {"query": "q", "frame_paths": ["frame.png"] * 3, "duration_seconds": 2.5}, tmp_path)
    assert explicit.operation == "ground_video"
    assert explicit.request["duration_seconds"] == 2.5
    with pytest.raises(BenchmarkError):
        resolve_task_case("text_video_to_temporal_span",
                          {"query": "q", "image_path": "frame.png", "duration_seconds": 0},
                          tmp_path)
