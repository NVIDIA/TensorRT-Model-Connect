# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from array import array
import json

import pytest

from trtmc_benchmark.catalog import ManifestCatalog, resolve_case
from trtmc_benchmark.cli import main


def resolve_records(tmp_path, capsys, task, cases, records, *options, managed=False):
    root = tmp_path / "catalog"
    manifest = root / "example/tests/manifests/model.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "name": "model", "family": "example", "task": task, "bundle": "model.bundle",
        "precision": "fp32", "testcases": cases,
    }))
    data = tmp_path / "records.json"
    data.write_text(json.dumps([{"request": item} for item in records]))
    args = ["run", "--model", "model", "--manifest-root", str(root),
            "--data", str(data), "--dry-run", *options]
    for case in cases:
        args.extend(["--case", case["name"]])
    if managed:
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text('{"model_type":"example"}')
        args.extend(["--model-dir", str(checkpoint), "--bundle-cache", str(tmp_path / "cache")])
    else:
        bundle = tmp_path / "model.bundle"
        bundle.touch()
        args.extend(["--no-build", "--bundle", str(bundle)])
    assert main(args) == 0
    return json.loads(capsys.readouterr().out)


def test_multiple_cases_keep_managed_bundle_selection(tmp_path, capsys):
    cases = [{"name": name, "prompt": "template"} for name in ("first", "second")]
    resolved = resolve_records(tmp_path, capsys, "text_continuation", cases,
                               [{"prompt": "record"}], managed=True)
    assert len(resolved) == 2
    assert all(c["bundle_is_explicit"] is False for c in resolved)
    assert all(c["request"]["prompt"] == "record" for c in resolved)


def test_batch_image_records_select_the_actual_prompt_array(tmp_path, capsys):
    cases = [{"name": "batch", "inputs": {"batch_prompts": ["template"]}}]
    resolved = resolve_records(tmp_path, capsys, "image_generation_batch", cases,
                               [{"prompt": ["new", "second"]}, {"batch_prompts": ["third"]}])
    assert [c["request"]["prompt"] for c in resolved] == [["new", "second"], ["third"]]
    assert [c["request"]["batch_size"] for c in resolved] == [2, 1]
    assert all("batch_prompts" not in c["request"] for c in resolved)


def test_translation_record_alias_and_canonical_field_override_cli_equally(tmp_path, capsys):
    cases = [{"name": "translation", "test_prompt": "template", "source_language": "eng_Latn",
              "target_language": "fra_Latn"}]
    resolved = resolve_records(tmp_path, capsys, "text_translation", cases,
                               [{"prompt": "one"}, {"source_text": "two"}],
                               "--set", 'request.source_text="cli"', "--sweep", "measurement.warmup=0,2")
    assert [c["request"]["source_text"] for c in resolved] == ["one", "two", "one", "two"]
    assert all("prompt" not in c["request"] for c in resolved)
    assert all(c["sources"]["source_text"].startswith("data file ") for c in resolved)


def test_recorded_frame_accepts_native_noise_without_requiring_a_noise_file(tmp_path, capsys):
    frame = tmp_path / "frame"
    frame.mkdir()
    (frame / "image.png").touch()
    (frame / "observation.json").write_text(json.dumps({"state": [1.0], "task": "pick up the bowl"}))
    noise = tmp_path / "default.f32"
    with noise.open("wb") as out:
        array("f", [1, -1]).tofile(out)
    cases = [{"name": "control", "inputs": {"frame": str(frame), "noise": str(noise)}}]
    resolved = resolve_records(tmp_path, capsys, "images_state_text_to_action_chunk", cases,
                               [{"noise": [0.25, -2.0]}, {"noise": []}, {"noise": str(noise)}, {},
                                {"noise": [1e40, -1e40]}])
    assert [c["request"]["noise"] for c in resolved] == [
        [0.25, -2.0], [], [1.0, -1.0], [1.0, -1.0], [1e40, -1e40],
    ]
    assert all(c["request"]["state"] == [1.0] for c in resolved)
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, "images_state_text_to_action_chunk", cases, [{"noise": [True]}])
    assert "noise must contain numbers" in capsys.readouterr().err


def test_semantic_batch_alias_wins_over_cli(tmp_path, capsys):
    cases = [{"name": "batch", "inputs": {"batch_prompts": ["template"]}}]
    results = resolve_records(tmp_path, capsys, "batch_text_to_image", cases,
                              [{"batch_prompts": ["first"]}, {"prompt": ["second"]}],
                              "--set", 'request.prompt=["cli"]')
    assert [case["request"]["prompt"] for case in results] == [["first"], ["second"]]
    assert all(case["sources"]["prompt"].startswith("data file ") for case in results)


def test_image_video_accepts_an_optional_record_prompt(tmp_path, capsys):
    cases = [{"name": "video", "initial_image": True}]
    records = [{"test_prompt": "waves"}, {"source_text": "sun"}, {"prompt": ""}, {}]
    results = resolve_records(tmp_path, capsys, "initial_image_text_to_video", cases, records)
    assert [case["request"]["prompt"] for case in results] == ["waves", "sun", "", ""]
    assert all(case["sources"]["prompt"].startswith("data file ") for case in results[:3])


def test_decision_record_retains_resolved_image_and_frame_paths(tmp_path):
    root = tmp_path / "catalog"
    manifest = root / "example/tests/manifests/model.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "name": "model", "family": "example", "task": "structured_decision",
        "bundle": "model.bundle", "precision": "fp32",
        "testcases": [{"name": "first", "inputs": {"document": "{}"}}],
    }))
    assets = manifest.parent.parent / "assets"
    assets.mkdir()
    for name in ("img.png", "frame.png"):
        (assets / name).touch()
    model = ManifestCatalog(root).resolve("model")
    case = resolve_case(model, tmp_path / "model.bundle", case_name="first",
                        external_request={"image_paths": ["assets/img.png"],
                                          "video_frame_paths": [["assets/frame.png"]]})
    assert case.request["image_paths"] == [str(assets / "img.png")]
    assert case.request["video_frame_paths"] == [[str(assets / "frame.png")]]
    assert case.sources["image_paths"] == case.sources["video_frame_paths"] == "external record"


@pytest.mark.parametrize("task", ["batch_speech_transcription", "batch_speech_translation",
                                  "mixed_batch_speech_to_text"])
def test_batch_speech_record_uses_prepared_items(tmp_path, capsys, task):
    wav = tmp_path / "sample.wav"
    wav.touch()
    options = {"kind": "translation", "target_language": "de"} if task == "mixed_batch_speech_to_text" else {}
    records = [{"items": [{"audio": str(wav), "config": {"seed": 7}, **options}]}]
    cases = [{"name": "batch", "inputs": {"items": [{"audio": "unused.wav"}]}}]
    case, = resolve_records(tmp_path, capsys, task, cases, records, "--set", "request.items=[]")
    assert case["request"]["items"] == [{"audio_path": str(wav), "config": {"seed": 7}, **options}]
    assert case["sources"]["items"].startswith("data file ")


def test_recorded_frame_protects_only_fields_derived_from_the_record(tmp_path, capsys):
    for name in ("original", "external"):
        frame = tmp_path / name
        frame.mkdir()
        (frame / "camera.png").touch()
        (frame / "observation.json").write_text(json.dumps({"state": [2.0], "task": name}))
    cases = [{"name": "act", "inputs": {"frame": str(tmp_path / "original")}}]
    records = [{"frame": str(tmp_path / "external")}, {"cameras": {"front": "camera.png"}}]
    first, second = resolve_records(tmp_path, capsys, "images_state_text_to_action_chunk", cases, records,
                                    "--set", 'request.prompt="cli"', "--set", "request.state=[0]")
    assert first["request"]["prompt"] == "external"
    assert first["request"]["state"] == [2.0]
    assert first["request"]["images"] == [{"name": "observation.images.camera",
                                           "image_path": str(tmp_path / "external/camera.png")}]
    assert all(first["sources"][key].startswith("data file ") for key in ("images", "state", "prompt"))
    assert second["request"]["images"] == [{"name": "front", "image_path": str(tmp_path / "original/camera.png")}]
    assert second["sources"]["images"].startswith("data file ")
    assert second["request"]["prompt"] == "cli" and second["request"]["state"] == [0]
    assert all("frame" not in row["request"] and "cameras" not in row["request"] for row in (first, second))


@pytest.mark.parametrize(("task", "template", "record", "expected"), [
    ("reranking", {"query": "template", "documents": ["old"]},
     {"prompt": "row", "documents": [11, 12]}, {"query": "row", "documents": ["11", "12"]}),
    ("series_to_point_forecast", {"past_values": [0.0]},
     {"past_values": ["1.25", "2.5"], "observed_mask": ["1", "0"]},
     {"past_values": [1.25, 2.5], "observed_mask": [1.0, 0.0]}),
    ("image_generation_batch", {"batch_prompts": ["one"], "batch_seeds": [3]},
     {"batch_seeds": [5]}, {"seeds": [5]}),
])
def test_native_record_fields_retain_their_normalized_values(tmp_path, capsys, task, template, record, expected):
    result, = resolve_records(tmp_path, capsys, task, [{"name": "case", "inputs": template}], [record])
    assert all(result["request"][name] == value for name, value in expected.items())
    assert all(result["sources"][name].startswith("data file ") for name in expected)
    assert not (record.keys() - expected.keys()) & result["request"].keys()


@pytest.mark.parametrize(("task", "aliases"), [
    ("robot_control", {"image": "image_path", "state": "state_path"}),
    ("stereo_disparity", {"left_image": "left_image_path", "right_image": "right_image_path"}),
])
def test_external_asset_pairs_keep_only_resolved_worker_paths(tmp_path, capsys, task, aliases):
    row = {}
    for operand in aliases:
        path = tmp_path / operand
        path.touch()
        row[operand] = str(path)
    case, = resolve_records(tmp_path, capsys, task,
                            [{"name": "case", "inputs": dict.fromkeys(aliases, "unused")}], [row])
    assert case["request"] == {target: row[operand] for operand, target in aliases.items()}
    assert all(case["sources"][name].startswith("data file ") for name in aliases.values())


@pytest.mark.parametrize(("task", "template", "record", "expected"), [
    ("text_generation", {"test_prompt": "hi"},
     {"generation_mode": "autoregressive", "threshold": "0.7", "num_inference_steps": 5},
     {"text_generation_mode": "autoregressive", "confidence_threshold": 0.7, "num_steps": 5}),
    ("text_to_audio_video", {"prompt": "template"}, {"prompts": ["external"]}, {"prompt": "external"}),
    ("image_generation", {"test_prompt": "hi", "num_inference_steps": 9},
     {"num_sampling_steps": 5}, {"num_steps": 5}),
    ("initial_image_text_to_video", {"num_inference_steps": 9}, {"num_sampling_steps": 6}, {"num_steps": 6}),
    ("text_entity_pair_to_relation_scores", {"examples": [{"text": "A B", "subject": "A", "object": "B"}]},
     {"examples": [{"text": "Ada met Li", "subject": "Ada", "object": "Li"}]},
     {"prompt": "Ada met Li", "subject_span": [0, 3], "object_span": [8, 10]}),
])
def test_record_aliases_take_precedence_on_canonical_worker_fields(tmp_path, capsys, task, template, record, expected):
    options = [arg for key in expected for arg in ("--set", f"request.{key}=null")]
    result, = resolve_records(tmp_path, capsys, task, [{"name": "case", **template}], [record], *options)
    assert all(result["request"][key] == value for key, value in expected.items())
    assert all(result["sources"][key].startswith("data file ") for key in expected)
    assert not (record.keys() - expected.keys()) & result["request"].keys()


@pytest.mark.parametrize("task", ["speech_to_speech", "speech_to_speech_response"])
def test_record_speech_limit_uses_the_worker_field(tmp_path, capsys, task):
    audio = tmp_path / "input.wav"
    audio.touch()
    cases = [{"name": "speech", "speech_test_max_frames": 4, "inputs": {"audio": str(audio)}}]
    result, = resolve_records(tmp_path, capsys, task, cases, [{"speech_test_max_frames": 12}],
                              "--set", "request.max_new_tokens=1")
    assert result["request"]["max_new_tokens"] == 12
    assert result["sources"]["max_new_tokens"].startswith("data file ")
    assert "speech_test_max_frames" not in result["request"]


@pytest.mark.parametrize("examples", [[], [None], ["invalid"], {}, None])
def test_explicit_invalid_relation_examples_cannot_fall_back_to_template(tmp_path, capsys, examples):
    cases = [{"name": "relation", "text": "A B", "subject": "A", "object": "B"}]
    task = "text_entity_pair_to_relation_scores"
    ordinary, = resolve_records(tmp_path, capsys, task, cases, [{}])
    assert ordinary["request"] == {"prompt": "A B", "subject_span": [0, 1], "object_span": [2, 3]}
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, task, cases, [{"examples": examples}])
    assert "examples" in capsys.readouterr().err


@pytest.mark.parametrize("spelling", ["num_steps", "num_inference_steps", "num_sampling_steps"])
def test_explicit_video_steps_reach_worker_before_cli_or_sweep(tmp_path, capsys, spelling):
    cases = [{"name": "video", "num_inference_steps": 9}]
    records = [{spelling: count} for count in (-1, 0, 4)] + [{}]
    runs = resolve_records(tmp_path, capsys, "initial_image_text_to_video", cases, records,
                           "--set", "request.num_steps=15", "--sweep", "request.num_steps=3,8")
    assert [r["request"]["num_steps"] for r in runs] == [-1, 0, 4, 3, -1, 0, 4, 8]
    assert all(runs[i]["sources"]["num_steps"].startswith("data file ") for i in (0, 1, 2, 4, 5, 6))


@pytest.mark.parametrize(("task", "bad"), [
    ("document_words_to_token_features", {"words": []}),
    ("document_words_to_token_features", {"words": None}),
    ("image_trimap_to_alpha", {"trimap_path": None}),
    ("image_trimap_to_alpha", {"trimap": ""}),
    ("image_text_to_points", {"prompt": 3}),
    ("masked_video_text_to_video", {"mask_path": None}),
    ("masked_video_text_to_video", {"mask": []}),
    ("masked_video_text_to_video", {"prompt": 3}),
    ("audio_video_text_to_text", {"prompt": None}),
    ("video_segmentation", {"prompt": 3}),
    ("text_to_audio_video", {"prompts": [None]}),
    ("text_continuation", {"prompt_repeat": {"text": "x" * 4096, "count": 4097}}),
    ("text_continuation", {"prompt_repeat": {"text": "", "separator": "x" * 4096, "count": 4098}}),
    ("video_text_to_text", {"prompt": "video", "num_frames": False}),
    ("video_text_to_text", {"prompt": "video", "num_frames": 1.7}),
    ("video_text_to_video_edit", {"prompt": "edit", "num_frames": 1.5}),
    ("masked_video_text_to_video", {"frame_paths": ["example.png"], "num_frames": -1}),
    ("masked_video_text_to_video", {"frame_paths": ["example.png"], "num_frames": False}),
    ("video_classification", {"frames": -1}),
    ("video_segmentation", {"num_frames": 1 << 32}),
    ("video_to_token_features", {"num_frames": False}),
    ("text_video_to_relevance", {"queries": ["a"], "num_frames": 1.5}),
    ("text_video_to_relevance", {"queries": [None]}),
    ("image_generation_batch", {"batch_prompts": ["new"], "seeds": None}),
    ("image_generation_batch", {"batch_prompts": ["new"], "seeds": [1.2]}),
    ("image_generation_batch", {"batch_prompts": ["new"], "seeds": [2**32]}),
    ("series_to_point_forecast", {"past_values": [True]}),
    ("series_to_point_forecast", {"past_values": [1], "observed_mask": None}),
    ("series_to_point_forecast", {"past_values": [None], "observed_mask": [1]}),
    ("series_to_point_forecast", {"past_values": [0], "observed_mask": [False]}),
    ("text_image_to_relevance", {"queries": ["cat"], "query": "dog"}),
])
def test_explicit_invalid_record_never_becomes_a_template_input(tmp_path, task, bad):
    from trtmc_benchmark.task_adapters import ExternalRecordCase, resolve_task_case
    from trtmc_benchmark.types import BenchmarkError

    (tmp_path / "example.png").touch()
    case = ExternalRecordCase({"image_path": "example.png"}, bad)
    with pytest.raises(BenchmarkError):
        resolve_task_case(task, case, tmp_path)


def test_relevance_record_owns_the_resolved_query_array(tmp_path, capsys):
    image = tmp_path / "sample.png"
    image.touch()
    cases = [{"name": "case", "image_path": str(image), "queries": ["template"]}]
    rows = [{"query": "row"}, {"query": "positive", "negative_query": "negative"}]
    resolved = resolve_records(tmp_path, capsys, "text_image_to_relevance", cases, rows,
                               "--set", 'request.queries=["cli"]')
    assert [row["request"]["queries"] for row in resolved] == [["row"], ["positive", "negative"]]
    for item in resolved:
        assert item["sources"]["queries"].startswith("data file ")
        assert "query" not in item["request"] and "negative_query" not in item["request"]


@pytest.mark.parametrize("task", ["series_to_point_forecast", "series_to_quantile_forecast",
                                  "series_to_point_and_quantile_forecast"])
def test_forecast_retains_missing_values_only_at_masked_positions(tmp_path, capsys, task):
    cases = [{"name": "case", "inputs": {"past_values": [3, 4]}}]
    record = {"past_values": [None, "2.5"], "observed_mask": ["0", 1]}
    row, = resolve_records(tmp_path, capsys, task, cases, [record])
    assert row["request"]["past_values"] == [None, 2.5]
    assert row["request"]["observed_mask"] == [0.0, 1.0]
    assert all(row["sources"][key].startswith("data file ") for key in record)


def test_mask_record_replaces_the_other_template_representation(tmp_path, capsys):
    image = tmp_path / "frame.png"
    mask = tmp_path / "mask.f32"
    image.touch()
    mask.touch()
    cases = [{"name": "clip", "image_path": str(image), "mask_path": str(mask)}]
    explicit, inherited = resolve_records(tmp_path, capsys, "masked_video_text_to_video", cases,
                                          [{"mask": {"width": 3}}, {}])
    assert explicit["request"]["mask"] == {"width": 3} and "mask_path" not in explicit["request"]
    assert explicit["sources"]["mask"].startswith("data file ")
    assert inherited["request"]["mask_path"] == str(mask) and "mask" not in inherited["request"]


def test_legacy_forecast_allows_an_empty_mask(tmp_path, capsys):
    cases = [{"name": "case", "inputs": {"past_values": [3, 4]}}]
    row, = resolve_records(tmp_path, capsys, "time_series_forecast", cases, [{"observed_mask": []}])
    assert row["request"]["observed_mask"] == []


@pytest.mark.parametrize("key", ["seeds", "batch_seeds"])
def test_single_video_rejects_batch_seeds_instead_of_using_a_template_seed(tmp_path, capsys, key):
    task = "initial_image_text_to_video"
    cases = [{"name": "clip", "initial_image": True, "seed": 12}]
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, task, cases, [{key: [7]}])
    assert "seed" in capsys.readouterr().err
    supplied, omitted = resolve_records(tmp_path, capsys, task, cases, [{"seed": 0}, {}])
    assert supplied["request"]["seed"] == 0
    assert supplied["sources"]["seed"].startswith("data file ")
    assert omitted["request"]["seed"] == 12


@pytest.mark.parametrize("task", ["image_generation", "image_generation_batch", "initial_image_text_to_video"])
@pytest.mark.parametrize("has_defaults", [False, True])
def test_legacy_image_controls_keep_numeric_types_through_overrides(tmp_path, capsys, task, has_defaults):
    inputs = {"batch_prompts": ["hello"]} if task == "image_generation_batch" else {}
    case = {"name": "sample", "prompt": "hello", "inputs": inputs}
    values = {"seed": 7, "height": 16, "width": 32, "guidance_scale": 2.5, "cfg_scale": 1.25, "num_steps": 8}
    if has_defaults:
        case.update(dict.fromkeys(values, 1))
    row = {key: str(value) for key, value in values.items()}
    resolved = resolve_records(tmp_path, capsys, task, [case], [row],
                               "--set", "request.seed=12", "--sweep", "request.width=48,64")
    for item in resolved:
        for name, expected in values.items():
            assert item["request"][name] == expected
            assert type(item["request"][name]) is type(expected)
            assert item["sources"][name].startswith("data file ")


@pytest.mark.parametrize(("name", "value"), [
    ("seed", False), ("height", 1.5), ("width", None), ("guidance_scale", "nan"), ("cfg_scale", []),
    ("seed", "4294967303"), ("height", -2**31 - 1), ("num_steps", 2**31), ("cfg_scale", "1e100"),
])
def test_bad_legacy_image_controls_are_reported_at_resolution(tmp_path, capsys, name, value):
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, "image_generation",
                        [{"name": "sample", "prompt": "hello"}], [{name: value}])
    assert name in capsys.readouterr().err


@pytest.mark.parametrize("task", ["image_generation", "image_generation_batch", "initial_image_text_to_video"])
def test_zero_dimensions_from_a_record_are_not_replaced_by_the_build_profile(tmp_path, task):
    root = tmp_path / "families"
    manifest = root / "sample/tests/manifests/model.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "family": "sample", "name": "model", "bundle": "model.bundle", "task": task,
        "image_height": 320, "image_width": 576, "precision": "fp32",
        "testcases": [{"name": "case", "prompt": "hello", "inputs": {"batch_prompts": ["hello"]}}],
    }))
    model = ManifestCatalog(root).resolve("model")
    bundle = tmp_path / "model.bundle"
    row = resolve_case(model, bundle, case_name="case", external_request={"height": 0, "width": "0"})
    assert row.request["height"] == row.request["width"] == 0
    assert row.sources["height"] == row.sources["width"] == "external record"
    inherited = resolve_case(model, bundle, case_name="case", external_request={})
    assert (inherited.request["height"], inherited.request["width"]) == (320, 576)


def test_video_preserves_seed_outside_the_legacy_image_range(tmp_path, capsys):
    video, = resolve_records(tmp_path, capsys, "initial_image_text_to_video",
                             [{"name": "clip", "initial_image": True}], [{"seed": "4294967295"}])
    assert video["request"]["seed"] == 2**32 - 1


@pytest.mark.parametrize("prompts", [["first", "second"], ["first", False]])
def test_video_record_requires_one_prompt(tmp_path, capsys, prompts):
    cases = [{"name": "video", "prompts": ["a", "b"]}]
    row, = resolve_records(tmp_path, capsys, "text_to_audio_video", cases, [{"prompts": ["new"]}])
    assert row["request"]["prompt"] == "new"
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, "text_to_audio_video", cases, [{"prompts": prompts}])
    assert "single prompt" in capsys.readouterr().err


@pytest.mark.parametrize("field", ["document_path", "prompt_file", "noise", "request_path"])
def test_data_file_inputs_resolve_within_the_record_directory(tmp_path, field):
    from trtmc_benchmark.cli import _load_data_requests
    from trtmc_benchmark.types import BenchmarkError

    root = tmp_path / "data"
    root.mkdir()
    data = root / "cases.json"
    item = root / "sample.txt"
    item.write_text("sample")
    for value in (item.name, str(item)):
        data.write_text(json.dumps({field: value}))
        (_, record), = _load_data_requests(data)
        assert record[field] == str(item)
    sibling = tmp_path / "other.txt"
    sibling.write_text("other")
    link = root / "other"
    link.symlink_to(sibling)
    for value in (str(sibling), "../other.txt", link.name):
        data.write_text(json.dumps({field: value}))
        with pytest.raises(BenchmarkError, match="data directory"):
            _load_data_requests(data)


def test_recorded_observation_stays_in_the_data_directory(tmp_path):
    from trtmc_benchmark.cli import _load_data_requests
    from trtmc_benchmark.types import BenchmarkError

    frame = tmp_path / "data" / "frame"
    frame.mkdir(parents=True)
    data = frame.parent / "records.json"
    data.write_text(json.dumps({"config": {"noise": "mode"}}))
    assert _load_data_requests(data)[0][1] == {"config": {"noise": "mode"}}
    data.write_text(json.dumps({"frame": "frame"}))
    observation = tmp_path / "sample.json"
    observation.write_text("{}")
    (frame / "observation.json").symlink_to(observation)
    with pytest.raises(BenchmarkError, match="data directory"):
        _load_data_requests(data)


def test_decision_record_media_can_override_nested_inputs(tmp_path, capsys):
    image = tmp_path / "image.png"
    image.touch()
    old = tmp_path / "old.png"
    old.touch()
    cases = [{"name": "record", "inputs": {"document": "{}", "image_paths": [str(old)]}}]
    rows = [{"image_paths": [str(image)]}, {"image_paths": []}]
    results = resolve_records(tmp_path, capsys, "structured_decision", cases, rows)
    assert [row["request"]["image_paths"] for row in results] == [[str(image)], []]


def test_external_request_uses_public_fields(tmp_path, capsys):
    cases = [{"name": "sample", "inputs": {"prompt": "original"}}]
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, "text_continuation", cases, [{"inputs": {"prompt": "other"}}])
    assert "inputs" in capsys.readouterr().err


@pytest.mark.parametrize("task", [
    "video_to_token_features", "text_video_to_relevance",
    "video_text_to_video_edit", "masked_video_text_to_video",
    "video_classification", "video_segmentation", "video_text_to_text",
])
def test_record_frame_paths_replace_the_template_image(tmp_path, capsys, task):
    image = tmp_path / "template.ppm"
    frame = tmp_path / "sample.ppm"
    image.touch()
    frame.touch()
    case = {"name": "video", "image_path": str(image), "prompt": "describe", "num_frames": 4}
    if task == "text_video_to_relevance":
        case["queries"] = ["query"]
    paths = [str(frame), str(image), str(frame)]
    row, = resolve_records(tmp_path, capsys, task, [case], [{"frame_paths": paths}])
    assert row["request"]["frame_paths"] == paths
    assert "image_path" not in row["request"] and "num_frames" not in row["request"]
    assert row["sources"]["frame_paths"].startswith("data file ")
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, task, [case], [{"frame_paths": paths, "image_path": str(image)}])
    assert "frame_paths" in capsys.readouterr().err


def test_frame_count_alias_maps_to_the_worker_field(tmp_path, capsys):
    case = {"name": "video", "image_path": str(tmp_path / "frame.png"), "frames": 4}
    (tmp_path / "frame.png").touch()
    row, = resolve_records(tmp_path, capsys, "video_classification", [case], [{"frames": 2}])
    assert row["request"]["num_frames"] == 2 and "frames" not in row["request"]
    assert row["sources"]["num_frames"].startswith("data file ")


def test_data_file_resolves_ordered_media_paths_in_place(tmp_path, capsys):
    for name in ("one.ppm", "two.ppm"):
        (tmp_path / name).touch()
    cases = [{"name": "record", "inputs": {"document": "{}"}}]
    order = ["two.ppm", "one.ppm", "two.ppm"]
    supplied = {"image_paths": order, "video_frame_paths": [order, ["one.ppm"]]}
    case, = resolve_records(tmp_path, capsys, "structured_decision", cases, [supplied])
    expected = [str(tmp_path / p) for p in order]
    assert case["request"]["image_paths"] == expected
    assert case["request"]["video_frame_paths"] == [expected, [str(tmp_path / "one.ppm")]]


@pytest.mark.parametrize("task", ["video_text_to_video_edit", "masked_video_text_to_video"])
def test_ordered_record_video_owns_the_frame_count(tmp_path, capsys, task):
    frame = tmp_path / "frame.png"
    frame.touch()
    cases = [{"name": "edit", "prompt": "edit", "image_path": str(frame)}]
    video = {"frame_paths": [str(frame)]}
    row, = resolve_records(tmp_path, capsys, task, cases, [video])
    assert row["request"]["num_frames"] == 1
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, task, cases, [{**video, "num_frames": 5}])
    assert "num_frames" in capsys.readouterr().err


def test_record_video_is_not_replaced_by_a_benchmark_still(tmp_path, capsys):
    image = tmp_path / "sample.png"
    image.touch()
    cases = [{"name": "edit", "prompt": "edit", "image_path": str(image)}]
    record = {"frame_paths": [image.name, image.name]}
    runs = resolve_records(tmp_path, capsys, "video_text_to_video_edit", cases, [record],
                           "--set", "request.image_path=other", "--sweep", "request.image_paths=[first],[second]")
    assert len(runs) == 2
    for row in runs:
        assert row["request"]["frame_paths"] == [str(image), str(image)]
        assert not {"image_path", "image_paths"} & row["request"].keys()


def test_record_text_source_replaces_opposite_override(tmp_path, capsys):
    rows = resolve_records(tmp_path, capsys, "text_continuation", [{"name": "txt", "prompt": "old"}],
                           [{"token_ids": [1, 2]}, {"prompt": "new"}],
                           "--set", "request.prompt=other", "--sweep", "request.token_ids=[3],[4]")
    assert len(rows) == 4
    for text, prompt in zip(rows[::2], rows[1::2], strict=True):
        assert text["request"]["token_ids"] == [1, 2] and "prompt" not in text["request"]
        assert prompt["request"]["prompt"] == "new" and "token_ids" not in prompt["request"]


def test_record_can_switch_between_one_image_and_an_ordered_list(tmp_path, capsys):
    image = tmp_path / "sample.png"
    image.touch()
    one = {"image_path": str(image)}
    multiple = {"image_paths": [str(image), str(image)]}
    for template, record in ((one, multiple), (multiple, one)):
        cases = [{"name": "edit", "prompt": "edit", **template}]
        row, = resolve_records(tmp_path, capsys, "images_text_to_image_edit", cases, [record])
        assert {k: row["request"][k] for k in record} == record
        assert not template.keys() & row["request"].keys()


def test_public_control_request_needs_no_recorded_frame(tmp_path, capsys):
    image = tmp_path / "front.ppm"
    image.touch()
    cases = [{"name": "act", "inputs": {"observation": "template"}}]
    request = {"images": [{"name": "front", "image_path": image.name}],
               "state": [1.0, 2.0], "prompt": "move", "noise": [0.25, -2.0]}
    task = "images_state_text_to_action_chunk"
    row, = resolve_records(tmp_path, capsys, task, cases, [request])
    request["images"][0]["image_path"] = str(image)
    assert row["request"] == request
    for invalid in ({"images": []}, {"state": [False]}, {"images": [{"image_path": image.name}]}):
        with pytest.raises(SystemExit):
            resolve_records(tmp_path, capsys, task, cases, [{**request, **invalid}])


@pytest.mark.parametrize("task, name, key", [
    ("image_to_class_scores", "image", "image_path"),
    ("image_to_class_scores", "test_image", "image_path"),
    ("masked_video_text_to_video", "clip_image", "image_path"),
    ("speech_transcription", "audio", "audio_path"),
])
def test_record_asset_aliases_follow_the_data_directory(tmp_path, capsys, task, name, key):
    catalog = tmp_path / "catalog/example/tests"
    catalog.mkdir(parents=True)
    for root in (catalog, tmp_path):
        (root / "sample").touch()
    cases = [{"name": "test", key: "sample"}]
    original, row = resolve_records(tmp_path, capsys, task, cases, [{}, {name: "sample"}])
    assert original["request"][key] == str(catalog / "sample")
    assert row["request"][key] == str(tmp_path / "sample")
    assert row["sources"][key].startswith("data file ")


def test_record_trimap_and_tracking_aliases_use_the_data_directory(tmp_path, capsys):
    catalog = tmp_path / "catalog/example/tests"
    catalog.mkdir(parents=True)
    for root in (catalog, tmp_path):
        (root / "first").touch()
        (root / "second").touch()
    cases = [{"name": "matte", "image_path": "first", "trimap_path": "second"}]
    matte, = resolve_records(tmp_path, capsys, "image_trimap_to_alpha", cases, [{"trimap": "second"}])
    assert matte["request"] == {"image_path": str(catalog / "first"), "trimap_path": str(tmp_path / "second")}
    order = ["second", "first", "second"]
    cases = [{"name": "clip", "frame_paths": ["first"]}]
    tracked, = resolve_records(tmp_path, capsys, "frames_to_detected_mask_tracks", cases, [{"frames": order}])
    assert tracked["request"]["frame_paths"] == [str(tmp_path / name) for name in order]
    assert "frames" not in tracked["request"]


def test_mask_record_owns_both_forms_across_overrides_and_sweeps(tmp_path, capsys):
    image = tmp_path / "frame.png"
    mask = tmp_path / "mask.f32"
    image.touch()
    mask.touch()
    task = "masked_video_text_to_video"
    cases = [{"name": "edit", "image_path": str(image)}]
    rows = resolve_records(tmp_path, capsys, task, cases, [{"mask": {"width": 3}}, {}],
                           "--set", "request.mask_path=custom", "--sweep", "request.mask_path=first,second")
    for index, path in enumerate(("first", "second")):
        explicit, inherited = rows[2 * index:2 * index + 2]
        assert explicit["request"]["mask"] == {"width": 3}
        assert "mask_path" not in explicit["request"] and "mask_path" not in explicit["sources"]
        assert inherited["request"]["mask_path"] == path
    row, = resolve_records(tmp_path, capsys, task, cases, [{"mask_path": mask.name}],
                           "--set", 'request.mask={"width":7}')
    assert row["request"]["mask_path"] == str(mask) and "mask" not in row["request"]
    cases[0]["mask"] = {"width": 1}
    row, = resolve_records(tmp_path, capsys, task, cases, [{}], "--set", "request.mask_path=override")
    assert row["request"]["mask_path"] == "override" and "mask" not in row["request"]


def test_complete_record_does_not_open_a_replaced_template(tmp_path, capsys):
    stale = tmp_path / "stale.json"
    stale.write_text("invalid")
    cases = [{"name": "sample", "prompt_file": str(stale)}]
    rows = resolve_records(tmp_path, capsys, "text_continuation", cases, [{"prompt": "first"}, {"prompt": "next"}],
                           "--sweep", "measurement.warmup=0,1")
    assert [row["request"]["prompt"] for row in rows] == ["first", "next"] * 2
    assert [row["measurement"]["warmup"] for row in rows] == [0, 0, 1, 1]


@pytest.mark.parametrize("field", ["prompt", "text", "subject_span", "object_span", "subject", "object"])
def test_relation_record_uses_one_complete_representation(tmp_path, capsys, field):
    example = {"text": "Ada met Li", "subject": "Ada", "object": "Li"}
    task = "text_entity_pair_to_relation_scores"
    cases = [{"name": "relation", "examples": [example]}]
    mixed = {"examples": [example], field: [0, 1] if field.endswith("_span") else "X"}
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, task, cases, [mixed])
    assert "examples" in capsys.readouterr().err


def test_flat_relation_replaces_the_template_example(tmp_path, capsys):
    original = {"text": "Ada met Li", "subject": "Ada", "object": "Li"}
    cases = [{"name": "relation", "examples": [original]}]
    flat = {"prompt": "Ana saw Bo", "subject_span": [0, 3], "object_span": [8, 10]}
    converted, direct = resolve_records(tmp_path, capsys, "text_entity_pair_to_relation_scores", cases,
                                        [{"text": "Ana saw Bo", "subject": "Ana", "object": "Bo"}, flat])
    assert converted["request"] == direct["request"] == flat


@pytest.mark.parametrize("bad", [
    {"prompt": "Ada"},
    {"text": "Ada", "subject_span": [0, 3]},
    {"prompt": "Ada", "subject_span": [0, 3], "object_span": [4, 7]},
    {"prompt": "Ada met Li", "subject_span": [False, 3], "object_span": [8, 10]},
])
def test_incomplete_relation_never_borrows_template_fields(tmp_path, capsys, bad):
    original = {"text": "Ada met Li", "subject": "Ada", "object": "Li"}
    cases = [{"name": "relation", "examples": [original]}]
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, "text_entity_pair_to_relation_scores", cases, [bad])
