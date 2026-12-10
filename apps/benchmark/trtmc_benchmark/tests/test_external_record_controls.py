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
                               [{"noise": [0.25, -2.0]}, {"noise": []}, {"noise": str(noise)}, {}])
    assert [c["request"]["noise"] for c in resolved] == [[0.25, -2.0], [], [1.0, -1.0], [1.0, -1.0]]
    assert all(c["request"]["state"] == [1.0] for c in resolved)
    with pytest.raises(SystemExit):
        resolve_records(tmp_path, capsys, "images_state_text_to_action_chunk", cases, [{"noise": [True]}])
    assert "finite float32" in capsys.readouterr().err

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
