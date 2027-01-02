# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Testcases that state an empty prompt, a text-only request or another Task of their model."""

import json
import subprocess

import pytest

from trtmc_benchmark import builder, catalog
from trtmc_benchmark.task_adapters import resolve_task_case, supported_tasks
from trtmc_benchmark.types import BenchmarkError


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "page.png"
    path.write_bytes(b"png")
    return path


@pytest.mark.parametrize("stated", [{"prompt": ""}, {"inputs": {"prompt": ""}}])
def test_a_stated_empty_prompt_is_the_request(tmp_path, image, stated):
    # OCR runtimes take an image and an empty text part, as their family test sends it.
    ocr = resolve_task_case("images_text_to_text", {"image": image.name, **stated}, tmp_path)
    assert ocr.request == {"prompt": "", "image_path": str(image)}
    assert resolve_task_case("text_generation", stated, tmp_path).request["prompt"] == ""
    sample = resolve_task_case("image_generation", stated, tmp_path)
    assert sample.request["prompt"] == "" and sample.operation == "generate_image"


@pytest.mark.parametrize("task", ["images_text_to_text", "text_generation", "image_generation"])
def test_a_missing_prompt_is_still_an_error(tmp_path, image, task):
    for case in ({"image": image.name}, {"image": image.name, "inputs": {"prompt": None}}):
        with pytest.raises(BenchmarkError, match="non-empty prompt"):
            resolve_task_case(task, case, tmp_path)


def test_a_nonempty_text_wins_over_an_empty_prompt(tmp_path, image):
    case = {"prompt": "", "image": image.name, "inputs": {"text": "Read it."}}
    assert resolve_task_case("images_text_to_text", case, tmp_path).request["prompt"] == "Read it."


@pytest.mark.parametrize("task", ["images_text_to_text", "vision_language_generation"])
def test_a_stated_text_only_case_sends_no_image(tmp_path, image, task):
    text_only = resolve_task_case(task, {"prompt": "Capital?", "inputs": {"text_only": True}}, tmp_path)
    assert text_only.request["prompt"] == "Capital?" and "image_path" not in text_only.request
    with_image = resolve_task_case(task, {"prompt": "Capital?", "image": image.name}, tmp_path)
    assert with_image.request["image_path"] == str(image)
    # Without the flag, a missing image is an incomplete testcase (its family test may draw one).
    with pytest.raises(BenchmarkError, match="requires image"):
        resolve_task_case(task, {"prompt": "Capital?"}, tmp_path)
    with pytest.raises(BenchmarkError, match="names no image"):
        resolve_task_case(task, {"prompt": "Capital?", "image": image.name, "inputs": {"text_only": True}}, tmp_path)
    with pytest.raises(BenchmarkError, match="text_only must be a boolean"):
        resolve_task_case(task, {"prompt": "Capital?", "inputs": {"text_only": "yes"}}, tmp_path)


def test_initial_image_audio_video_sends_its_image(tmp_path, image):
    assert "initial_image_text_to_audio_video" in supported_tasks()
    case = {"prompt": "A lighthouse.", "image": image.name, "seed": 42, "num_steps": 10, "config": {"fps": 24.0}}
    resolved = resolve_task_case("initial_image_text_to_audio_video", case, tmp_path)
    assert resolved.operation == "generate_image"
    assert resolved.request == {
        "prompt": "A lighthouse.", "media_type": "video", "batch_size": 1, "image_path": str(image),
        "seed": 42, "num_steps": 10, "config": {"fps": 24.0},
    }
    with pytest.raises(BenchmarkError, match="requires image_path path"):
        resolve_task_case("initial_image_text_to_audio_video", {"prompt": "A lighthouse."}, tmp_path)
    with pytest.raises(BenchmarkError, match="requires a prompt"):
        resolve_task_case("initial_image_text_to_audio_video", {"image": image.name}, tmp_path)


def _model(tmp_path, task, testcases):
    manifest = tmp_path / "families/sample/tests/manifests/sample.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "name": "sample", "family": "sample", "task": task, "bundle": "sample.bundle", "precision": "fp32",
        "hf_id": "owner/sample", "hf_revision": "revision-a", "testcases": testcases,
    }))
    (tmp_path / "families/sample/tests/still.png").write_bytes(b"png")
    return catalog.ManifestCatalog(tmp_path / "families").resolve("sample")


def test_a_testcase_states_another_task_of_its_model(tmp_path):
    model = _model(tmp_path, "text_to_audio_video", [
        {"name": "t2av", "task_mode": "text_to_audio_video", "prompt": "Waves."},
        {"name": "i2av", "task_mode": "initial_image_text_to_audio_video", "prompt": "Waves.", "image": "still.png"},
        {"name": "inputs", "inputs": {"selected_task": "initial_image_text_to_audio_video"},
         "prompt": "Waves.", "image": "still.png"},
        {"name": "unknown-mode", "task_mode": "not_a_task", "prompt": "Waves."},
    ])
    bundle = tmp_path / "sample.bundle"
    assert catalog.resolve_case(model, bundle, case_name="t2av").selected_task is None
    assert catalog.resolve_case(model, bundle, case_name="unknown-mode").selected_task is None
    for name in ("i2av", "inputs"):
        case = catalog.resolve_case(model, bundle, case_name=name)
        assert case.selected_task == case.effective_task == "initial_image_text_to_audio_video"
        assert case.request["image_path"].endswith("still.png")
    # A stated selector must name a Task; it never falls back to the model Task.
    with pytest.raises(BenchmarkError, match="selected_task must be"):
        catalog.selected_task_for_case(_model(tmp_path, "text_to_audio_video", [
            {"name": "null", "inputs": {"selected_task": None}, "prompt": "Waves."}]))


def test_an_explicit_bundle_built_for_the_testcase_task_is_its_bundle(tmp_path, monkeypatch):
    model = _model(tmp_path, "text_to_audio_video", [
        {"name": "t2av", "prompt": "Waves."},
        {"name": "i2av", "task_mode": "initial_image_text_to_audio_video", "prompt": "Waves.", "image": "still.png"},
    ])
    bundle = tmp_path / "i2av.bundle"
    bundle.touch()
    (tmp_path / "trtmc").touch()
    checkpoint = {"hf_id": "owner/sample", "revision": "revision-a"}
    info = {"family": "sample", "task": "initial_image_text_to_audio_video", "provenance": {"checkpoint": checkpoint}}
    monkeypatch.setattr(builder.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, json.dumps(info), ""))
    manager = builder.BundleBuilder(tmp_path / "cache")

    def prepare(name):
        case = catalog.resolve_case(model, bundle, case_name=name).with_values(
            runtime_root=tmp_path, bundle_is_explicit=True)
        return manager.prepare([case], allow_build=False, rebuild=False, dry_run=False)

    (case,), (record,) = prepare("i2av")
    assert record.compatible_primary == "initial_image_text_to_audio_video"
    wire = case.worker_request()
    assert (wire["expected_task"], wire["selected_task"]) == ("initial_image_text_to_audio_video",) * 2
    # The bundle of another testcase's Task is still a mismatch.
    with pytest.raises(BenchmarkError, match="bundle identity mismatch"):
        prepare("t2av")
    # The model's own bundle is accepted as before; the worker checks that it binds the selected Task.
    info["task"] = "text_to_audio_video"
    (case,), (record,) = prepare("i2av")
    assert record.compatible_primary is None
    wire = case.worker_request()
    assert (wire["expected_task"], wire["selected_task"]) == ("text_to_audio_video", "initial_image_text_to_audio_video")
    info["provenance"] = {"checkpoint": {**checkpoint, "revision": "other"}}
    info["task"] = "initial_image_text_to_audio_video"
    with pytest.raises(BenchmarkError, match="checkpoint mismatch"):
        prepare("i2av")


def test_chat_template_controls_are_read_from_inputs(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"x")
    case = {
        "prompt": "Describe this image.",
        "image_path": str(image),
        "inputs": {"use_chat_template": True, "enable_thinking": False},
    }
    request = resolve_task_case("vision_language_generation", case, tmp_path).request
    assert request["use_chat_template"] is True and request["enable_thinking"] is False
    top = {**case, "use_chat_template": False}
    assert resolve_task_case("vision_language_generation", top, tmp_path).request[
        "use_chat_template"
    ] is False
    bare = {"prompt": "Describe this image.", "image_path": str(image)}
    request = resolve_task_case("vision_language_generation", bare, tmp_path).request
    assert request["use_chat_template"] is False and request["enable_thinking"] is True


def test_image_edit_passes_a_stated_image_format(tmp_path, image):
    case = {"prompt": "Edit", "inputs": {"image_path": str(image), "image_format": "uint8"}}
    request = resolve_task_case("images_text_to_image_edit", case, tmp_path).request
    assert request["image_format"] == "uint8" and request["image_path"] == str(image)
    bare = {"prompt": "Edit", "image_path": str(image)}
    assert "image_format" not in resolve_task_case("images_text_to_image_edit", bare, tmp_path).request
    with pytest.raises(BenchmarkError, match="image_format must be"):
        resolve_task_case(
            "images_text_to_image_edit", {**bare, "inputs": {"image_format": "uint16"}}, tmp_path
        )


def test_relevance_passes_a_stated_image_format(tmp_path, image):
    # ColPali-style document runtimes take 8-bit RGB only.
    case = {
        "query": "What is the revenue?",
        "inputs": {"image_path": str(image), "image_format": "uint8"},
    }
    request = resolve_task_case("text_image_to_relevance", case, tmp_path).request
    assert request == {
        "image_path": str(image),
        "queries": ["What is the revenue?"],
        "image_format": "uint8",
    }
    bare = {"query": "What is the revenue?", "image_path": str(image)}
    assert "image_format" not in resolve_task_case("text_image_to_relevance", bare, tmp_path).request
    with pytest.raises(BenchmarkError, match="image_format must be"):
        resolve_task_case(
            "text_image_to_relevance", {**bare, "inputs": {"image_format": "uint16"}}, tmp_path
        )
