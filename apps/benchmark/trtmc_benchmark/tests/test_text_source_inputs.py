# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from trtmc_benchmark.task_adapters import resolve_task_case
from trtmc_benchmark.types import BenchmarkError


@pytest.mark.parametrize("task", [
    "text_continuation", "conditional_text_generation",
    "text_to_pooled_features", "text_to_token_features", "text_to_head_scores",
])
def test_text_source_keeps_ids_empty_inputs_and_config(tmp_path, task):
    ids = [-(1 << 31), 0, (1 << 31) - 1]
    case = {"inputs": {"token_ids": ids}, "config": {"mode": "", "enabled": False}}
    resolved = resolve_task_case(task, case, tmp_path)
    assert resolved.request == {"token_ids": ids, "config": case["config"]}
    assert resolved.request["token_ids"] is not ids
    assert resolve_task_case(task, {"token_ids": []}, tmp_path).request == {"token_ids": []}
    assert resolve_task_case(task, {"prompt": ""}, tmp_path).request == {"prompt": ""}


@pytest.mark.parametrize("task", ["text_continuation", "conditional_text_generation"])
@pytest.mark.parametrize("invalid", [[True], [1.5], [1 << 31], [-(1 << 31) - 1], "[1]", None])
def test_generation_rejects_invalid_id_representation(tmp_path, task, invalid):
    with pytest.raises(BenchmarkError, match="int32 array"):
        resolve_task_case(task, {"token_ids": invalid}, tmp_path)


@pytest.mark.parametrize("source", [
    {"prompt": ""}, {"test_prompt": ""}, {"source_text": ""},
    {"prompt_file": "prompt.txt"}, {"prompt_repeat": {"text": "x", "count": 2}},
])
def test_generation_does_not_choose_between_ids_and_text(tmp_path, source):
    with pytest.raises(BenchmarkError, match="exactly one"):
        resolve_task_case("text_continuation", {"token_ids": [], **source}, tmp_path)


@pytest.mark.parametrize("task", [
    "text_generation", "vision_language_generation", "corrupted_text_reconstruction",
    "text_summarization", "images_text_to_text", "unconditional_text_generation", "text_to_embedding",
])
def test_other_input_contracts_do_not_discard_token_ids(tmp_path, task):
    with pytest.raises(BenchmarkError):
        resolve_task_case(task, {"prompt": "x", "token_ids": [7]}, tmp_path)


@pytest.mark.parametrize("task", [
    "text_translation", "text_to_audio", "text_to_speech", "streaming_text_to_speech",
])
@pytest.mark.parametrize("nested", [False, True])
def test_utf8_only_tasks_do_not_drop_ids_from_valid_text_requests(tmp_path, task, nested):
    inputs = {"prompt": "hello"}
    case = {"inputs": inputs} if nested else inputs
    resolved = resolve_task_case(task, case, tmp_path)
    text_key = "source_text" if task == "text_translation" else "prompt"
    assert resolved.request[text_key] == "hello"
    inputs["token_ids"] = [7]
    with pytest.raises(BenchmarkError, match="token_ids"):
        resolve_task_case(task, case, tmp_path)


def test_existing_embedding_encode_operation_uses_pooled_input_contract(tmp_path):
    case = {"token_ids": [7,9], "config": {"scale": 2.0}}
    resolved = resolve_task_case("text_to_embedding", case, tmp_path, operation="encode")
    assert resolved.operation == "encode"
    assert resolved.request == case
    with pytest.raises(BenchmarkError, match="embedding role"):
        resolve_task_case("text_to_embedding", {"prompt": "x", "role": "query"}, tmp_path,
                          operation="encode")


@pytest.mark.parametrize("name", [
    "max_new_tokens", "temperature", "top_k", "top_p", "min_p", "seed",
    "repetition_penalty", "use_chat_template", "enable_thinking",
])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("value", [0, False, ""])
def test_semantic_text_controls_preserve_explicit_values(tmp_path, name, nested, value):
    case = {"prompt": "hello", "inputs": {name: value}} if nested else {
        "prompt": "hello", name: value,
    }
    resolved = resolve_task_case("text_continuation", case, tmp_path)
    # Transport must not coerce invalid values before the family validates them.
    assert resolved.request == {"prompt": "hello", name: value}
    assert type(resolved.request[name]) is type(value)


@pytest.mark.parametrize("name", [
    "max_new_tokens", "temperature", "top_k", "top_p", "min_p", "seed",
    "repetition_penalty", "use_chat_template", "enable_thinking",
])
def test_semantic_text_controls_reject_duplicate_levels(tmp_path, name):
    case = {"prompt": "hello", name: 0, "inputs": {name: 0}}
    with pytest.raises(BenchmarkError, match=f"duplicate input/control for {name}"):
        resolve_task_case("text_continuation", case, tmp_path)


def test_semantic_text_controls_do_not_inject_defaults(tmp_path):
    assert resolve_task_case("text_continuation", {"prompt": "hello"}, tmp_path).request == {
        "prompt": "hello",
    }


def test_legacy_text_controls_keep_nested_temperature_and_other_defaults(tmp_path):
    case = {
        "prompt": "hello",
        "inputs": {
            "max_new_tokens": 0, "temperature": "0.5", "top_k": 7, "top_p": 0.8,
            "min_p": 0.1, "seed": 17, "repetition_penalty": 2.0,
            "use_chat_template": True, "enable_thinking": False,
        },
    }
    assert resolve_task_case("text_generation", case, tmp_path).request == {
        "prompt": "hello", "max_new_tokens": 128, "temperature": 0.5, "top_k": 1,
        "top_p": 1.0, "min_p": 0.0, "seed": -1, "repetition_penalty": 1.0,
        "use_chat_template": False, "enable_thinking": True,
    }


def test_legacy_text_controls_keep_coercions_and_top_level_precedence(tmp_path):
    case = {
        "prompt": "hello", "max_new_tokens": "7", "temperature": "0.5", "top_k": "3",
        "top_p": "0.8", "min_p": "0.1", "seed": "17", "repetition_penalty": "1.5",
        "use_chat_template": 0, "enable_thinking": "", "inputs": {"temperature": "0.9"},
    }
    assert resolve_task_case("text_generation", case, tmp_path).request == {
        "prompt": "hello", "max_new_tokens": 7, "temperature": 0.5, "top_k": 3,
        "top_p": 0.8, "min_p": 0.1, "seed": 17, "repetition_penalty": 1.5,
        "use_chat_template": False, "enable_thinking": False,
    }


# E2E manifests name their test inputs in other ways; the benchmark times the first entry.
@pytest.mark.parametrize("task", ["text_continuation", "text_generation", "text_to_token_features"])
@pytest.mark.parametrize("field", ["prompts", "texts", "queries", "questions"])
def test_e2e_manifest_text_lists_use_the_first_entry(tmp_path, task, field):
    resolved = resolve_task_case(task, {"name": "c", field: ["first", "second"]}, tmp_path)
    assert resolved.request["prompt"] == "first"


@pytest.mark.parametrize("case", [
    {"query": "a photo"}, {"requests": [{"prompt": "a photo", "seed": 1}]},
    {"inputs": ["a photo", "a dog"]}, {"inputs": [{"text": "a photo", "role": "query"}]},
])
def test_e2e_manifest_single_text_requests_and_text_batches(tmp_path, case):
    assert resolve_task_case("text_generation", case, tmp_path).request["prompt"] == "a photo"


def test_e2e_manifest_inputs_text_is_a_prompt(tmp_path):
    assert resolve_task_case("text_to_speech", {"inputs": {"text": "hello"}}, tmp_path).request["prompt"] == "hello"


@pytest.mark.parametrize("field", ["input_fixture", "input_text_file"])
@pytest.mark.parametrize(("name", "content"), [("p.json", '{"prompt": "from json"}'), ("p.txt", "from json\n")])
def test_e2e_manifest_text_files_are_read_from_tests_data(tmp_path, field, name, content):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / name).write_text(content, encoding="utf-8")
    for task in ("text_continuation", "text_generation"):
        assert resolve_task_case(task, {field: name}, tmp_path).request["prompt"] == "from json"


def test_explicit_prompt_still_wins_over_e2e_manifest_text(tmp_path):
    case = {"prompt": "explicit", "prompts": ["batch"]}
    assert resolve_task_case("text_continuation", case, tmp_path).request["prompt"] == "explicit"
    assert resolve_task_case("text_generation", case, tmp_path).request["prompt"] == "explicit"
    with pytest.raises(BenchmarkError, match="requires a prompt"):
        resolve_task_case("text_continuation", {"prompts": []}, tmp_path)


def test_relative_assets_fall_back_to_tests_data(tmp_path):
    (tmp_path / "data").mkdir()
    image = tmp_path / "data" / "cat.png"
    image.write_bytes(b"png")
    case = {"prompt": "What is this?", "image": "cat.png"}
    assert resolve_task_case("images_text_to_text", case, tmp_path).request["image_path"] == str(image)
    (tmp_path / "cat.png").write_bytes(b"root")
    assert resolve_task_case("images_text_to_text", case, tmp_path).request["image_path"] == str(tmp_path / "cat.png")
    with pytest.raises(BenchmarkError, match="does not exist"):
        resolve_task_case("images_text_to_text", {"prompt": "x", "image": "dog.png"}, tmp_path)


def test_e2e_manifest_image_batch_uses_the_first_image(tmp_path):
    (tmp_path / "data").mkdir()
    for name in ("a.jpg", "b.jpg"):
        (tmp_path / "data" / name).write_bytes(b"jpg")
    case = {"questions": ["What is this?"], "test_images": ["data/a.jpg", "data/b.jpg"]}
    request = resolve_task_case("images_text_to_text", case, tmp_path).request
    assert request["image_path"] == str(tmp_path / "data" / "a.jpg")
    assert request["prompt"] == "What is this?"


def test_e2e_manifest_top_level_audio(tmp_path):
    (tmp_path / "data").mkdir()
    audio = tmp_path / "data" / "speech.wav"
    audio.write_bytes(b"wav")
    request = resolve_task_case("speech_transcription", {"audio": "speech.wav"}, tmp_path).request
    assert request["audio_path"] == str(audio)


def test_transcription_reads_output_budget_and_language_spellings(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "speech.wav").write_bytes(b"wav")
    case = {"audio": "speech.wav", "max_output_tokens": 96, "inputs": {"language": "en"}}
    request = resolve_task_case("transcription", case, tmp_path).request
    assert (request["max_new_tokens"], request["language"]) == (96, "en")
    case = {"audio": "speech.wav", "max_new_tokens": 8, "max_output_tokens": 96, "language": "fr"}
    request = resolve_task_case("transcription", case, tmp_path).request
    assert (request["max_new_tokens"], request["language"]) == (8, "fr")


@pytest.mark.parametrize("task", ["text_continuation", "text_to_token_features"])
def test_e2e_token_id_sequences_use_the_first_sequence(tmp_path, task):
    case = {"token_ids": [[101, 7, 102], [101, 8, 9, 102]]}
    assert resolve_task_case(task, case, tmp_path).request == {"token_ids": [101, 7, 102]}
    with pytest.raises(BenchmarkError, match="int32 array"):
        resolve_task_case(task, {"token_ids": [[1], 2]}, tmp_path)
    with pytest.raises(BenchmarkError, match="int32 array"):
        resolve_task_case(task, {"token_ids": [[1.5]]}, tmp_path)


@pytest.mark.parametrize("task", ["text_continuation", "text_to_token_features"])
def test_testcase_input_selects_ids_or_text(tmp_path, task):
    # E2E testcases keep the text they tokenize next to the IDs they send.
    case = {"prompt": "hello", "token_ids": [1, 2]}
    assert resolve_task_case(task, {**case, "input": "token_ids"}, tmp_path).request == {
        "token_ids": [1, 2]
    }
    assert resolve_task_case(task, {**case, "input": "text"}, tmp_path).request == {"prompt": "hello"}


def test_masked_token_scores_accept_checkpoint_token_ids(tmp_path):
    case = {"prompt": "Je voudrais un <special1>.", "input": "token_ids", "token_ids": [0, 9, 5, 1]}
    resolved = resolve_task_case("masked_text_to_token_scores", case, tmp_path)
    assert resolved.request == {"token_ids": [0, 9, 5, 1]}
    assert resolve_task_case(
        "masked_text_to_token_scores", {"prompt": "x"}, tmp_path
    ).request == {"prompt": "x"}


def test_translation_reads_the_languages_of_the_first_e2e_pair(tmp_path):
    case = {
        "max_new_tokens": 64,
        "inputs": [
            {"text": "My name is Sarah.", "source": "eng", "target": "fra"},
            {"text": "Beijing.", "source": "cmn", "target": "eng"},
        ],
    }
    assert resolve_task_case("text_translation", case, tmp_path).request == {
        "source_text": "My name is Sarah.",
        "max_new_tokens": 64,
        "source_language": "eng",
        "target_language": "fra",
    }


def test_forecast_sends_other_inputs_as_task_config(tmp_path):
    inputs = {"past_values": [1.0, 2.0], "observed_mask": [0, 1], "series_id": 182, "last_month": 2}
    resolved = resolve_task_case("series_to_point_forecast", {"inputs": inputs}, tmp_path)
    assert resolved.request == {
        "past_values": [1.0, 2.0], "observed_mask": [0.0, 1.0], "series_id": 182, "last_month": 2,
    }


def test_recorded_frame_reads_a_testcase_camera_list(tmp_path):
    frame = tmp_path / "frame"
    frame.mkdir()
    (frame / "observation.json").write_text('{"state": [0.5], "task": "pick"}')
    for name in ("image", "wrist_image"):
        (frame / f"{name}.png").write_bytes(b"png")
    case = {"cameras": ["image", "wrist_image"], "inputs": {"frame": str(frame)}}
    request = resolve_task_case("images_state_text_to_action_chunk", case, tmp_path).request
    assert request["images"] == [
        {"name": "image", "image_path": str(frame / "image.png")},
        {"name": "wrist_image", "image_path": str(frame / "wrist_image.png")},
    ]
