# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from trtmc_benchmark.operations import operation_for_name
from trtmc_benchmark.task_adapters import default_operation, resolve_task_case, supported_tasks
from trtmc_benchmark.types import BenchmarkError


@pytest.mark.parametrize("task,operation,observed", [
    ("image_to_embedding", "embed_image", "embedding_vectors"),
    ("image_text_to_embedding", "embed_image", "embedding_vectors"),
    ("images_to_keypoint_matches", "match_keypoints", "image_pairs"),
    ("image_mask_exemplar_to_semantic_segmentation", "segment_exemplar", "segmented_images"),
    ("text_region_features_to_pretraining_scores", "region_pretraining_scores", "scored_sequences"),
    ("frames_points_to_mask_tracks", "track_points", "tracked_frames"),
    ("trajectory_to_control_predictions", "predict_trajectory", "trajectory_rows"),
])
def test_perception_tasks_have_an_operation_and_its_rate(task, operation, observed):
    assert task in supported_tasks()
    assert default_operation(task) == operation
    assert operation_for_name(operation).rate_metrics[0].observation_field == observed


def test_image_embedding_cases_select_the_task_of_their_inputs(tmp_path):
    (tmp_path / "page.png").write_bytes(b"fixture")
    image = resolve_task_case("image_to_embedding", {"image": "page.png"}, tmp_path)
    assert (image.operation, image.task) == ("embed_image", "image_to_embedding")
    assert image.request == {"image_path": str(tmp_path / "page.png")}
    caption = resolve_task_case(
        "image_to_embedding", {"inputs": {"image": "page.png", "text": "Archive services"}}, tmp_path
    )
    assert (caption.operation, caption.task) == ("embed_image", "image_text_to_embedding")
    assert caption.request == {"image_path": str(tmp_path / "page.png"), "text": "Archive services"}
    text = resolve_task_case("image_to_embedding", {"mode": "text", "text": "Send forms."}, tmp_path)
    assert (text.operation, text.task) == ("embed", "text_to_embedding")
    assert text.request == {"prompt": "Send forms.", "role": "document"}
    query = resolve_task_case("image_to_embedding", {"query": "records office"}, tmp_path)
    assert query.request == {"prompt": "records office", "role": "query"}
    with pytest.raises(BenchmarkError, match="image_path"):
        resolve_task_case("image_to_embedding", {"name": "no-input"}, tmp_path)
    with pytest.raises(BenchmarkError, match="embed"):
        resolve_task_case("image_to_embedding", {"image": "page.png"}, tmp_path, operation="embed")


def test_keypoint_and_exemplar_requests_name_their_images(tmp_path):
    for name in ("a.png", "b.png", "labels.i32"):
        (tmp_path / name).write_bytes(b"fixture")
    pair = resolve_task_case(
        "images_to_keypoint_matches", {"first_image": "a.png", "second_image": "b.png"}, tmp_path
    )
    assert pair.request == {"first_image_path": str(tmp_path / "a.png"),
                            "second_image_path": str(tmp_path / "b.png")}
    listed = resolve_task_case("images_to_keypoint_matches", {"image_paths": ["a.png", "b.png"]}, tmp_path)
    assert listed.request == pair.request
    with pytest.raises(BenchmarkError):
        resolve_task_case("images_to_keypoint_matches", {"image_paths": ["a.png"]}, tmp_path)
    exemplar = resolve_task_case(
        "image_mask_exemplar_to_semantic_segmentation",
        {"image": "a.png", "exemplar_image": "b.png", "exemplar_mask": "labels.i32"},
        tmp_path,
    )
    assert exemplar.operation == "segment_exemplar"
    assert exemplar.request == {"image_path": str(tmp_path / "a.png"),
                                "exemplar_image_path": str(tmp_path / "b.png"),
                                "exemplar_mask_path": str(tmp_path / "labels.i32")}


def test_region_pretraining_request_pads_visual_operands_to_the_region_count(tmp_path):
    case = {"prompt": "a [MASK].", "input_ids": [101, 103, 102], "attention_mask": [1, 1, 1],
            "token_type_ids": [0, 0, 0], "visual_attention_mask": [1, 0], "visual_token_type_ids": [0, 1],
            "image_text_alignment": [[1, -1], [-1, -1]], "region_count": 3, "region_seed": 35,
            "region_width": 4, "pad_to_limits": True, "max_sequence_length": 5}
    request = resolve_task_case("text_region_features_to_pretraining_scores", case, tmp_path).request
    assert request == {
        "token_ids": [101, 103, 102, 0, 0], "text_attention_mask": [1, 1, 1, 0, 0],
        "text_segment_ids": [0, 0, 0, 0, 0], "region_attention_mask": [1, 0, 0],
        "region_segment_ids": [0, 1, 1], "alignment": [[1, -1], [-1, -1], [-1, -1]],
        "region_count": 3, "region_width": 4, "region_seed": 35,
    }
    with pytest.raises(BenchmarkError, match="region_width"):
        resolve_task_case("text_region_features_to_pretraining_scores",
                          {"input_ids": [101], "region_count": 1, "region_seed": 1}, tmp_path)


def test_point_tracking_and_trajectory_requests(tmp_path):
    (tmp_path / "frame.png").write_bytes(b"fixture")
    tracks = resolve_task_case(
        "frames_points_to_mask_tracks",
        {"frame_paths": ["frame.png", "frame.png"], "points": [[10, 20]], "object_id": 2},
        tmp_path,
    )
    assert tracks.operation == "track_points"
    assert tracks.request == {"frame_paths": [str(tmp_path / "frame.png")] * 2,
                              "points": [[10.0, 20.0, 1.0]], "object_id": 2}
    with pytest.raises(BenchmarkError, match="points"):
        resolve_task_case("frames_points_to_mask_tracks", {"frame_paths": ["frame.png"]}, tmp_path)
    seeded = resolve_task_case(
        "trajectory_to_control_predictions",
        {"length": 7, "seed": 31, "start_timestep": 100, "mask": [1, 0], "state_dim": 11,
         "action_dim": 3},
        tmp_path,
    )
    assert seeded.operation == "predict_trajectory"
    assert seeded.request == {"length": 7, "state_dim": 11, "action_dim": 3, "seed": 31,
                              "start_timestep": 100, "attention_mask": [1, 0]}
    with pytest.raises(BenchmarkError, match="state_dim"):
        resolve_task_case("trajectory_to_control_predictions", {"length": 1, "seed": 17}, tmp_path)
    explicit = resolve_task_case(
        "trajectory_to_control_predictions",
        {"states": [[0.0]], "actions": [[1.0]], "returns_to_go": [[2.0]], "timesteps": [0]},
        tmp_path,
    )
    assert explicit.request == {"states": [[0.0]], "actions": [[1.0]], "returns_to_go": [[2.0]],
                                "timesteps": [0]}
