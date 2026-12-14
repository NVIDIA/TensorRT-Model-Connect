# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from trtmc_benchmark.operations import operation_for_name
from trtmc_benchmark.task_adapters import resolve_task_case
from trtmc_benchmark.types import BenchmarkError


@pytest.mark.parametrize("task", ["structured_decision", "visual_decision_record_to_scored_answers"])
def test_document_and_media_order_are_preserved(tmp_path, task):
    document = '{"questions":{"z":{},"a":{}},"state":"café"}'
    (tmp_path / "record.json").write_text(document)
    for name in ("first.png", "second.png"):
        (tmp_path / name).write_bytes(b"fixture")
    resolved = resolve_task_case(
        task,
        {
            "inputs": {
                "document_path": "record.json",
                "image_paths": ["second.png", "first.png"],
                "video_frame_paths": [["first.png", "second.png", "first.png"]],
                "max_state_tokens": 17,
            }
        },
        tmp_path,
    )
    assert resolved.operation == "decide"
    assert resolved.request["document"] == document
    assert resolved.request["image_paths"] == [
        str(tmp_path / "second.png"),
        str(tmp_path / "first.png"),
    ]
    assert resolved.request["video_frame_paths"] == [
        [str(tmp_path / p) for p in ("first.png", "second.png", "first.png")]
    ]
    assert resolved.request["max_state_tokens"] == 17
    assert resolved.measurement.timing_scope == "public_task_call_wall"
    assert operation_for_name("decide").rate_metrics[0].observation_field == "questions"


def test_record_task_keeps_the_document_and_only_explicit_config(tmp_path):
    document = '{ "id": "first", "questions": {} }'
    case = {"document": document}
    resolved = resolve_task_case("decision_record_to_scored_answers", case, tmp_path)
    assert resolved.request == {"document": document, "image_paths": [], "video_frame_paths": []}
    assert (resolved.measurement.warmup, resolved.measurement.iterations) == (5, 30)
    case["inputs"] = {"max_state_tokens": 0}
    assert resolve_task_case("decision_record_to_scored_answers", case, tmp_path).request["max_state_tokens"] == 0


@pytest.mark.parametrize("visual", [False, True])
def test_semantic_decision_config_is_forwarded_once(tmp_path, visual):
    task = "decision_record_to_scored_answers"
    case = {"document": "{}", "config": {"max_state_tokens": 5}}
    if visual:
        task = "visual_decision_record_to_scored_answers"
        (tmp_path / "image.ppm").write_text("P3\n1 1\n255\n0 0 0\n")
        case["image_paths"] = ["image.ppm"]
    request = resolve_task_case(task, case, tmp_path).request
    assert request["config"] == {"max_state_tokens": 5}
    assert "max_state_tokens" not in request
    with pytest.raises(BenchmarkError, match="duplicate flat/nested"):
        resolve_task_case(task, {**case, "max_state_tokens": 0}, tmp_path)
    with pytest.raises(BenchmarkError, match="testcase.config"):
        resolve_task_case(task, {**case, "inputs": {"config": {}}}, tmp_path)


def test_decision_task_selection_requires_matching_operands(tmp_path):
    (tmp_path / "image.ppm").write_text("P3\n1 1\n255\n0 0 0\n")
    with pytest.raises(BenchmarkError, match="record-only"):
        resolve_task_case("decision_record_to_scored_answers",
                          {"document": "{}", "image_paths": ["image.ppm"]}, tmp_path)
    with pytest.raises(BenchmarkError, match="requires an image or video"):
        resolve_task_case("visual_decision_record_to_scored_answers", {"document": "{}"}, tmp_path)


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"document": {}},
        {"document": "{}", "document_path": "record.json"},
        {"document": "{}", "image_paths": "file.png"},
        {"document": "{}", "video_frame_paths": [[]]},
        {"document_path": "prefix\0suffix"},
        {"document": "{}", "image_paths": ["prefix\0suffix"]},
        {"document": "{}", "video_frame_paths": [["prefix\0suffix"]]},
    ],
)
def test_invalid_decision_request_fails_before_execution(tmp_path, inputs):
    with pytest.raises(BenchmarkError):
        resolve_task_case("structured_decision", {"inputs": inputs}, tmp_path)


@pytest.mark.parametrize("task", ["structured_decision", "decision_record_to_scored_answers",
                                  "visual_decision_record_to_scored_answers"])
def test_missing_document_identifies_the_requested_task(tmp_path, task):
    with pytest.raises(BenchmarkError, match=rf"^{task} requires a JSON document"):
        resolve_task_case(task, {"inputs": {}}, tmp_path)
