# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest

from trtmc_aiperf_plugins.accuracy import compare_token_exact, compare_top1, compare_vector
from trtmc_aiperf_qual import judge
from trtmc_aiperf_qual.config import ConfigError
from trtmc_aiperf_qual.services import platform_id
from trtmc_aiperf_qual.suites import Suite, request_sha, select

RECORDS = [{"id": str(i), "task": "a" if i < 5 else "b"} for i in range(10)]


@pytest.mark.parametrize("selection, expected", [
    ({"method": "first", "count": 3}, ["0", "1", "2"]),
    ({"method": "stride", "count": 3}, ["0", "3", "6"]),
    ({"method": "indices", "indices": [9, 2]}, ["9", "2"]),
    ({"method": "first", "count": 2, "per_task": True}, ["0", "1", "5", "6"]),
])
def test_selection_is_deterministic(selection, expected):
    assert [r["id"] for r in select(RECORDS, selection)] == expected


def test_selection_rejects_out_of_range_indices():
    with pytest.raises(ConfigError):
        select(RECORDS, {"method": "indices", "indices": [10]})


def _suite(prompts):
    samples = [{"sample_id": str(i), "task": "t", "request": {"prompt": p}, "request_sha": request_sha({"prompt": p})}
               for i, p in enumerate(prompts)]
    return Suite("s", "key-" + "".join(prompts), samples, {})


GB300 = {"gpu_arch": "sm100", "packages": {"torch": "2.12.0"}, "cuda": "13.0"}


def test_platform_id_is_readable_and_stable():
    assert platform_id(GB300).startswith("sm100-") and platform_id(GB300) == platform_id(dict(GB300))
    assert platform_id(GB300) != platform_id({**GB300, "cuda": "13.1"})


def test_token_exact_reports_first_divergence():
    ok, reason, _, _ = compare_token_exact({"token_ids": [1, 2, 3], "text": "x"}, {"token_ids": [1, 9, 3], "text": "y"})
    assert not ok and "token 1" in reason
    assert compare_token_exact({"token_ids": [1], "text": ""}, {"token_ids": [1], "text": ""})[0]


def test_top1_and_vector_comparators():
    assert compare_top1({"scores": [0.1, 0.9]}, {"scores": [0.2, 0.8]})[0]
    assert not compare_top1({"scores": [0.9, 0.1]}, {"scores": [0.2, 0.8]})[0]
    assert compare_vector({"values": [1, 0]}, {"values": [1, 0.01]})[0]
    assert not compare_vector({"values": [1, 0]}, {"values": [0, 1]})[0]


@pytest.mark.parametrize("candidate, reference, expected", [(90, 100, "green"), (97, 100, "yellow"), (110, 100, "red")])
def test_light_uses_perf_matrix_rule(candidate, reference, expected):
    assert judge.light(candidate, reference, 5) == expected


def test_perf_white_when_unstable_or_outputs_differ():
    stable = {"p50_ms": 10.0, "ci_percent": 1.0, "per_run_p50_ms": [9.95, 10.0, 10.05], "work": [[]]}
    common = dict(margin_percent=5, max_ci_percent=5, output_reason="")
    assert judge.judge_performance(stable, stable, outputs_match=True, **common)["light"] == "yellow"
    noisy = {"p50_ms": 10.0, "ci_percent": 9.0, "per_run_p50_ms": [9.6, 10.0, 10.4], "work": [[]]}
    unstable = judge.judge_performance(noisy, stable, outputs_match=True, **common)
    assert unstable["light"] == "white" and "CI" in unstable["reasons"][0]
    slow = {"p50_ms": 40.0, "ci_percent": 9.0, "per_run_p50_ms": [38.4, 40.0, 41.6], "work": [[]]}
    wide = judge.judge_performance(stable, slow, outputs_match=True, **common)  # even a decisive interval
    assert wide["light"] == "white" and "native CI" in wide["reasons"][0]
    assert judge.judge_performance(stable, stable, outputs_match=False, **common)["light"] == "white"
    unproven = judge.judge_performance(stable, {**stable, "work": []}, outputs_match=True, **common)
    assert unproven["light"] == "white" and "no work evidence" in unproven["reasons"][0]


def test_the_instance_guard_widens_both_bounds_of_the_perf_light():
    """green needs the interval above 1.05 x (1 + guard), red below 0.95 / (1 + guard): an effect of a server
    instance up to the guard cannot by itself turn a yellow light green or red."""
    def side(p50):
        return {"p50_ms": p50, "ci_percent": 0.1, "per_run_p50_ms": [p50 * 0.999, p50, p50 * 1.001], "work": [[]]}

    common = dict(margin_percent=5, max_ci_percent=5, outputs_match=True, output_reason="")
    native = side(110.0)
    assert judge.judge_performance(side(100.0), native, **common)["light"] == "green"  # 1.10 > 1.05
    guarded = judge.judge_performance(side(100.0), native, guard_percent=9, **common)
    assert guarded["light"] == "yellow" and guarded["guard_percent"] == 9 and "1.145" in guarded["reasons"][0]
    assert judge.judge_performance(side(90.0), native, guard_percent=9, **common)["light"] == "green"  # 1.22
    assert judge.judge_performance(side(100.0), side(90.0), **common)["light"] == "red"  # 0.90 < 0.95
    assert judge.judge_performance(side(100.0), side(90.0), guard_percent=9, **common)["light"] == "yellow"
    assert judge.judge_performance(side(100.0), side(85.0), guard_percent=9, **common)["light"] == "red"  # < 0.872


def test_across_runs_confidence_interval():
    stats = judge.across_runs([10.0, 10.2, 9.8])
    assert stats["runs"] == 3 and abs(stats["p50_ms"] - 10.0) < 1e-9
    assert 4.9 < stats["ci_percent"] < 5.0  # t(2)=4.303 * 0.2/sqrt(3) / 10
    assert judge.across_runs([None])["p50_ms"] is None
    assert judge.across_runs([5.0])["ci_percent"] is None


def test_best_aggregation_uses_fastest_run_and_does_not_gate_stability():
    best = judge.across_runs([30.7, 28.4, 30.5], "best")
    assert best["p50_ms"] == 28.4 and best["ci_percent"] > 5
    candidate = judge.across_runs([5.74, 5.73, 5.74])
    candidate["work"] = best["work"] = [[]]
    verdict = judge.judge_performance(candidate, best, margin_percent=5, max_ci_percent=5, outputs_match=True,
                                      output_reason="")
    assert verdict["light"] == "green" and not verdict["reasons"]
    with pytest.raises(ValueError):
        judge.across_runs([1.0], "median")


def test_answer_line_compares_only_the_answer():
    from trtmc_aiperf_plugins.accuracy import compare_answer_line

    assert compare_answer_line({"text": " D\n\nQuestion: x"}, {"text": " D\n\nQuestion: y"})[0]
    assert not compare_answer_line({"text": " C\n"}, {"text": " D\n"})[0]


def test_wer_and_edit_distance_comparators():
    from trtmc_aiperf_plugins.accuracy import compare_edit_distance, compare_wer, word_error_rate

    assert word_error_rate("the cat sat", "The cat, sat.") == 0.0
    assert abs(word_error_rate("the cat", "the cat sat") - 1 / 3) < 1e-9
    assert compare_wer({"text": "a b c d e f g h i j"}, {"text": "a b c d e f g h i x"}, max_wer=0.1)[0]
    assert not compare_wer({"text": "a b"}, {"text": "a c"}, max_wer=0.1)[0]
    assert compare_edit_distance({"text": "Red car"}, {"text": "red  car"})[0]
    assert not compare_edit_distance({"text": "blue"}, {"text": "red"}, max_distance=0.15)[0]


def test_box_parity_matches_same_class_by_iou():
    from trtmc_aiperf_plugins.accuracy import compare_boxes

    reference = {"boxes": [0, 0, 10, 10, 20, 20, 30, 30], "class_ids": [1, 2]}
    assert compare_boxes({"boxes": [1, 1, 10, 10, 20, 20, 30, 31], "class_ids": [1, 2]}, reference)[0]
    assert not compare_boxes({"boxes": [0, 0, 10, 10, 20, 20, 30, 30], "class_ids": [1, 3]}, reference)[0]
    assert not compare_boxes({"boxes": [0, 0, 10, 10], "class_ids": [1]}, reference)[0]  # recall 0.5
    assert compare_boxes({"boxes": [], "class_ids": []}, {"boxes": [], "class_ids": []})[0]


def test_mask_parity_semantic_and_binary():
    from trtmc_aiperf_plugins.accuracy import compare_mask

    semantic = {"height": 2, "width": 50, "mask": [1] * 50 + [2] * 50}
    near = {"height": 2, "width": 50, "mask": [1] * 50 + [2] * 49 + [1]}
    ok, reason, _, _ = compare_mask(near, semantic, min_pixel_accuracy=0.99, min_mean_iou=0.94)
    assert ok and "pixel accuracy 0.9900" in reason
    binary = {"height": 1, "width": 4, "num_masks": 2, "masks": [1, 1, 0, 0, 0, 1, 1, 0]}
    assert compare_mask(binary, binary, min_mask_iou=0.7)[0]
    shifted = {**binary, "masks": [1, 1, 0, 0, 0, 0, 1, 1]}
    assert not compare_mask(shifted, binary, min_mask_iou=0.7)[0]
    assert not compare_mask({**binary, "height": 2}, binary)[0]


def test_json_manifest_jsonl_explode_and_file_fields(tmp_path):
    import hashlib

    from trtmc_aiperf_qual.config import Environment
    from trtmc_aiperf_qual.suites import _json_manifest_records

    root = tmp_path / "data" / "set"
    root.mkdir(parents=True)
    manifest = root / "m.jsonl"
    manifest.write_text(json.dumps({"a": "x", "b": "y", "img": "i.png"}) + "\n")
    env = Environment({"data_root": str(tmp_path / "data")})
    source = {"path": "set/m.jsonl", "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "file_fields": ["img"], "explode": ["a", "b"]}
    records = _json_manifest_records(source, env)
    assert [(r["id"], r["text"]) for r in records] == [("0:a", "x"), ("0:b", "y")]
    assert records[0]["img"] == str(root / "i.png")
    with pytest.raises(ConfigError):
        _json_manifest_records({**source, "sha256": "0" * 64}, env)


REPOSITORY = __import__("pathlib").Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("accuracy, lights, category", [
    ([{"status": "pass"}], {"eager": "green", "compile": "green"}, "pass"),
    ([{"status": "pass"}], {"eager": "green", "compile": "red"}, "pass"),  # compile: reported only
    ([{"status": "pass"}], {"eager": "n/a", "compile": "green"}, "error"),
    ([{"status": "fail"}], {"eager": "green", "compile": "green"}, "acc-issue"),
    ([], {"eager": "green", "compile": "green"}, "error"),
    ([{"status": "pass"}], {"eager": "white", "compile": "green"}, "perf-inconclusive"),
    ([{"status": "pass"}], {"eager": "green", "compile": "n/a"}, "pass"),
    ([{"status": "pass"}], {"eager": "n/a", "compile": "n/a"}, "error"),
    ([{"status": "not-comparable"}], {"eager": "green", "compile": "green"}, "not-comparable"),
    ([{"status": "inconclusive"}], {"eager": "green", "compile": "green"}, "acc-inconclusive"),
])
def test_verdict_categories(accuracy, lights, category):
    result = {"accuracy": [{"suite": "s", **item} for item in accuracy],
              "performance": [{"reference_mode": mode, "light": light} for mode, light in lights.items()]}
    assert judge.verdict(result, expected_suites=["s"], expected_modes=1)["category"] == category


@pytest.mark.parametrize("performance, perf", [
    ([{"reference_mode": "compile", "qualifying": True, "light": "green"}], "green"),
    # eager timed in place of a failed torch.compile decides Perf as the configured mode would have
    ([{"reference_mode": "eager", "configured_mode": "compile", "qualifying": True, "light": "red"}], "red"),
    ([{"reference_mode": "eager", "qualifying": True, "light": "green"},
      {"reference_mode": "compile", "qualifying": False, "light": "red"}], "green"),  # a second mode: reported only
    ([{"reference_mode": "compile", "qualifying": True, "light": "n/a"}], "error"),
])
def test_the_first_configured_native_mode_decides_perf(performance, perf):
    result = {"accuracy": [{"suite": "s", "status": "pass"}], "performance": performance}
    assert judge.verdict(result, expected_suites=["s"], expected_modes=1)["perf"] == perf


def test_a_profile_pins_its_native_model_to_eager(tmp_path):
    import shutil

    import yaml

    from trtmc_aiperf_qual.config import Environment
    from trtmc_aiperf_qual.models import CONFIG_ROOT, resolve_model

    root = tmp_path / "config"
    shutil.copytree(CONFIG_ROOT, root)
    override = root / "models" / "gpt2-125m.yaml"
    config = yaml.safe_load(override.read_text()) or {}
    config["reference"] = {**(config.get("reference") or {}), "mode": "eager"}
    override.write_text(yaml.safe_dump(config))
    gpt2 = resolve_model("gpt2-125m", Environment({"repo": str(REPOSITORY)}), root)
    assert gpt2["reference"]["mode"] == "eager" and gpt2["performance"]["reference_modes"] == ["eager"]


def test_numeric_parity_matches_shapes_exactly_and_vectors_by_cosine():
    from trtmc_aiperf_plugins.accuracy import compare_numeric

    reference = {"shape": [1, 3], "values": [1.0, 2.0, 3.0], "runtime_ms": 5.0, "note": "x"}
    assert compare_numeric({"shape": [1, 3], "values": [1.0, 2.0, 3.001], "runtime_ms": 99.0}, reference)[0]
    assert not compare_numeric({"shape": [3, 1], "values": [1.0, 2.0, 3.0]}, reference)[0]
    assert not compare_numeric({"shape": [1, 3], "values": [3.0, 2.0, -1.0]}, reference)[0]
    assert not compare_numeric({"valid_pixels": 188255}, {"valid_pixels": 188139})[0]
    assert compare_numeric({"valid_pixels": 188255}, {"valid_pixels": 188139}, count_rtol=0.01)[0]
    assert not compare_numeric({"shape": [1, 3]}, {"shape": [1, 4]}, count_rtol=0.5)[0]
    with pytest.raises(ValueError):
        compare_numeric({"text": "a"}, {"text": "b"})


def test_scores_image_and_audio_parity():
    from trtmc_aiperf_plugins.accuracy import compare_audio, compare_image, compare_scores
    from trtmc_perf_serving.digests import audio_digest, image_digest
    import numpy as np

    assert compare_scores({"scores": [0.9, 0.1, 0.5]}, {"scores": [0.8, 0.2, 0.4]})[0]
    assert not compare_scores({"scores": [0.1, 0.9]}, {"scores": [0.9, 0.1]})[0]
    frame = np.tile(np.linspace(0, 255, 128, dtype=np.uint8)[None, :, None], (96, 1, 3))
    same = image_digest([frame])
    assert compare_image({"media_digest": same}, {"media_digest": image_digest([frame.astype(np.float32) / 255.0])})[0]
    assert not compare_image({"media_digest": image_digest([frame[:, :64]])}, {"media_digest": same})[0]
    tone = np.sin(np.arange(16000) / 16000 * 2 * np.pi * 440).astype(np.float32)
    assert compare_audio({"audio_digest": audio_digest(tone, 16000)}, {"audio_digest": audio_digest(tone * 0.9, 16000)})[0]
    assert not compare_audio({"audio_digest": audio_digest(tone[:4000], 16000)}, {"audio_digest": audio_digest(tone, 16000)})[0]


def test_models_are_derived_from_the_catalog_and_task_defaults():
    from trtmc_aiperf_qual.config import Environment
    from trtmc_aiperf_qual.models import resolve_model

    environment = Environment({"repo": str(REPOSITORY)})
    qwen = resolve_model("qwen3-0.6b-fp16", environment)
    # Gold-scored MMLU 0-shot on the shipped catalog bundle; Perf times the catalog testcase.
    assert qwen["accuracy_source"] == "absolute"
    assert [(item["suite"], item["endpoint"]) for item in qwen["absolute"]] == [("mmlu-0shot", "chat")]
    assert qwen["candidate"]["bundle"] == "qwen3-0.6b-fp16/qwen3-0.6b-fp16.bundle" and not qwen["candidate"]["build"]
    assert qwen["performance"]["suite"]["source"] == {"kind": "catalog_testcase", "profile": "qwen3-0.6b-fp16"}
    assert qwen["reference"]["mode"] == "compile" and qwen["performance"]["reference_modes"] == ["compile"]
    assert "service_metrics" not in qwen["performance"]
    small = resolve_model("falcon-rw-1b", environment)  # MMLU is near chance: LAMBADA
    assert [item["suite"] for item in small["absolute"]] == ["lambada"] and small["candidate"]["max_sequence_length"] == 256
    detr = resolve_model("detr-resnet-50", environment)
    coco, = detr["absolute"]  # COCO mAP in DETR's own class numbering at the threshold its bundle fixes
    assert coco["metric_params"] == {"label_space": "coco-category-id"}
    assert coco["suite_definition"]["request"] == {}
    assert detr["reference"]["backend"] == "reference" and detr["reference"]["requirements"] == "families/detr/requirements.txt"
    stories = resolve_model("mixtral-stories-15m", environment)
    assert [item["suite"] for item in stories["absolute"]] == ["tinystories"]
    import shutil
    import tempfile

    from trtmc_aiperf_qual.config import CONFIG_ROOT

    with tempfile.TemporaryDirectory() as directory:  # `absolute: []`: no accuracy scheme, reported as an error
        root = Path(directory) / "config"
        shutil.copytree(CONFIG_ROOT, root)
        (root / "models/mixtral-stories-15m.yaml").write_text("absolute: []\n")
        assert resolve_model("mixtral-stories-15m", environment, root=root)["accuracy_source"] == "missing"
        (root / "models/mixtral-stories-15m.yaml").write_text("accuracy_source: none\n")
        with pytest.raises(ConfigError, match="accuracy_note"):
            resolve_model("mixtral-stories-15m", environment, root=root)
    random = resolve_model("qwen3-moe-tiny-random", environment)  # random weights: Perf only
    assert random["accuracy_source"] == "none" and not random["absolute"] and "random" in random["accuracy_note"]
    assert random["performance"]["suite"]["source"]["kind"] == "catalog_testcase"
    tiny = resolve_model("deepseek-v2-tiny", environment)
    assert tiny["accuracy_source"] == "absolute" and [item["suite"] for item in tiny["absolute"]] == ["mmlu-0shot"]
    assert tiny["candidate"]["max_sequence_length"] == 512
    fnet = resolve_model("fnet-base", environment)
    assert fnet["reference"]["adapter"] == "families/fnet/reference/adapter.py"
    assert fnet["reference"]["options"]["max_sequence_length"] == fnet["candidate"]["max_sequence_length"]
    world = resolve_model("sana-wm-bidirectional", environment)  # the family's own native adapter
    assert world["reference"]["backend"] == "reference" and world["reference"]["adapter"].startswith("families/sana_wm/")
    with tempfile.TemporaryDirectory() as directory:  # without it no generic adapter serves a world model
        root = Path(directory) / "config"
        shutil.copytree(CONFIG_ROOT, root)
        (root / "models/sana-wm-bidirectional.yaml").unlink()
        assert resolve_model("sana-wm-bidirectional", environment, root=root)["reference"]["backend"] == "unsupported"


def test_config_models_is_the_only_definition_of_a_profile(tmp_path):
    """sana-wm-bidirectional: its native adapter and its reference build policy both come from config/models; without
    that file the profile has its Task defaults alone (a family holds no AIPerf settings)."""
    import shutil

    from trtmc_aiperf_qual.config import CONFIG_ROOT
    from trtmc_aiperf_qual.models import resolve_model

    reference = resolve_model("sana-wm-bidirectional", _environment())["reference"]
    assert reference["adapter"] == "families/sana_wm/reference/adapter.py" and reference["build_isolation"] is False
    root = tmp_path / "config"
    shutil.copytree(CONFIG_ROOT, root)
    (root / "models/sana-wm-bidirectional.yaml").unlink()
    alone = resolve_model("sana-wm-bidirectional", _environment(), root=root)["reference"]
    assert "adapter" not in alone and "build_isolation" not in alone


def test_task_sdk_migrations_keep_their_tasks_qualification():
    """Encoders migrated to text_to_pooled_features, Bark to text_to_audio and the eagle_vlm reranker to
    text_query_documents_to_relevance keep their old benchmarks, and a profile's own suites still replace them
    (dpr-ctx-encoder)."""
    from trtmc_aiperf_qual.models import resolve_model

    for profile in ("fnet-base", "deberta-base", "distilbert-base-uncased"):
        model = resolve_model(profile, _environment())
        assert (model["task"], model["operation"]) == ("text_to_pooled_features", "encode")
        assert [item["suite"] for item in model["absolute"]] == ["encoder-parity"]
    dpr = resolve_model("dpr-ctx-encoder", _environment())
    assert [item["suite"] for item in dpr["absolute"]] == ["scifact-retrieval", "stsb"]
    bark = resolve_model("bark-small", _environment())
    assert (bark["task"], bark["operation"]) == ("text_to_audio", "generate_audio")
    assert [item["check"] for item in bark["supplementary"]] == ["tts_intelligibility"]
    assert bark["performance"]["output_grader"] == "parity_audio"
    rerank = resolve_model("nemotron-rerank-vl-1b-v2", _environment())
    assert (rerank["task"], rerank["operation"]) == ("text_query_documents_to_relevance", "rerank")
    assert [item["suite"] for item in rerank["absolute"]] == ["scifact-rerank"]
    assert rerank["performance"]["output_grader"] == "parity_scores"


def test_speech_to_speech_response_uses_generic_task_defaults():
    import yaml

    from trtmc_aiperf_qual.config import CONFIG_ROOT

    tasks = yaml.safe_load((CONFIG_ROOT / "tasks.yaml").read_text())["tasks"]
    response = tasks["speech_to_speech_response"]
    assert "absolute" not in response
    assert response["performance"]["output_grader"] == "parity_audio"


def test_personaplex_profiles_enable_response_parity_with_the_same_gate():
    from trtmc_aiperf_qual.models import resolve_model

    environment = _environment()
    base = resolve_model("personaplex-7b", environment)
    fp8 = resolve_model("personaplex-7b-fp8", environment)
    assert base["task"] == fp8["task"] == "speech_to_speech_response"
    base_parity = next(
        item for item in base["absolute"] if item["suite"] == "speech-response-parity"
    )
    fp8_parity = next(
        item for item in fp8["absolute"] if item["suite"] == "speech-response-parity"
    )

    assert base_parity["metric"] == fp8_parity["metric"] == "audio_parity"
    assert base_parity["suite_definition"]["request"] == fp8_parity["suite_definition"]["request"] == {
        "max_new_tokens": 300,
        "tail_frames": 125,
    }
    assert base_parity["suite_definition"]["suite"] == "librispeech-test-clean-speech-20"
    assert fp8_parity["suite_definition"] == base_parity["suite_definition"]
    assert (
        base_parity["gate"]
        == fp8_parity["gate"]
        == {
            "min_duration_ratio": 0.8,
            "max_duration_ratio": 1.2,
            "min_rms_ratio": 0.5,
            "max_rms_ratio": 2.0,
            "max_log_spectral_distance": 3.0,
        }
    )


def test_image_to_boxes_keeps_coco_without_the_threshold_its_tasks_do_not_declare():
    """The Task SDK detection families fix their score threshold in the bundle and reject a score_threshold config
    (422): image_to_boxes keeps COCO mAP and the box parity, and no longer sends the suite's threshold."""
    from trtmc_aiperf_qual.models import resolve_model

    environment = _environment()
    for profile in ("yolov8n", "yolov10n", "yolov5n"):
        model = resolve_model(profile, environment)
        coco, = model["absolute"]
        assert (coco["suite"], coco["metric"], model["performance"]["output_grader"]) == (
            "coco-map", "coco_map", "parity_boxes")
        assert "score_threshold" not in coco["suite_definition"].get("request", {})
    yolo11, = resolve_model("yolo11n", environment)["absolute"]  # object_detection still takes it
    assert yolo11["suite_definition"]["request"] == {"score_threshold": 0.25}


def test_migrated_text_encoders_keep_their_benchmarks():
    """text_to_embedding keeps embedding's benchmarks; text_to_token_features keeps encode's on every token."""
    import yaml

    from trtmc_aiperf_qual.config import CONFIG_ROOT

    tasks = yaml.safe_load((CONFIG_ROOT / "tasks.yaml").read_text())["tasks"]
    assert tasks["text_to_embedding"] == tasks["embedding"]
    assert tasks["text_to_token_features"] == {**tasks["encoding"], "reference": {"options": {"all_tokens": True}}}


def test_scored_decisions_use_record_parity():
    import yaml

    from trtmc_aiperf_qual.config import CONFIG_ROOT

    tasks = yaml.safe_load((CONFIG_ROOT / "tasks.yaml").read_text())["tasks"]
    for task in ("decision_record_to_scored_answers", "visual_decision_record_to_scored_answers"):
        assert tasks[task] is tasks["structured_decision"]


def test_migrated_decoder_language_models_keep_their_benchmarks():
    """text_continuation (the qwen3 profiles migrated to the Task SDK) keeps text_generation's benchmarks."""
    import yaml

    from trtmc_aiperf_qual.config import CONFIG_ROOT

    tasks = yaml.safe_load((CONFIG_ROOT / "tasks.yaml").read_text())["tasks"]
    assert tasks["text_continuation"] == tasks["text_generation"]


def test_a_benchmark_without_its_suite_is_a_configuration_error_of_the_profile(tmp_path):
    """A Task's benchmark whose suite each profile states (action_chunk_parity), named by a profile that states none:
    the profile's configuration error, never an exception that stops a campaign's other profiles."""
    import yaml

    from trtmc_aiperf_qual.config import CONFIG_ROOT, ConfigError, Environment
    from trtmc_aiperf_qual.models import resolve_model

    tasks = yaml.safe_load((CONFIG_ROOT / "tasks.yaml").read_text())
    tasks["benchmarks"]["stated_per_profile"] = {"suite": "parity", "metric": "action_parity", "gate": {}}
    tasks["tasks"]["text_continuation"] = {**tasks["tasks"]["text_continuation"], "absolute": ["stated_per_profile"]}
    root = tmp_path / "config"
    root.mkdir()
    (root / "tasks.yaml").write_text(yaml.safe_dump(tasks))
    with pytest.raises(ConfigError, match="qwen3-0.6b-fp16: benchmark 'parity' names no suite_definition"):
        resolve_model("qwen3-0.6b-fp16", Environment({"repo": str(REPOSITORY)}), root=root)


def test_text_encoders_that_need_custom_framing_or_pooling_use_family_adapters():
    from trtmc_aiperf_qual.config import Environment
    from trtmc_aiperf_qual.models import resolve_model
    from trtmc_aiperf_qual.selection import catalog

    excluded = {profile.name: profile.excluded for profile in catalog(REPOSITORY)}
    env = Environment({"repo": str(REPOSITORY)})
    expected = {
        "gte-base-en-v1_5": "families/gte/reference/adapter.py",
        "gte-base-en-v1_5-fp16": "families/gte/reference/adapter.py",
        "gte-base-en-v1_5-fp8": "families/gte/reference/adapter.py",
        "nomic-embed-text-v1_5": "families/nomic_bert/reference/adapter.py",
        "nomic-embed-text-v1_5-fp16": "families/nomic_bert/reference/adapter.py",
        "deberta-v3-base": "families/deberta_v2/reference/adapter.py",
        "deberta-v3-base-fp16": "families/deberta_v2/reference/adapter.py",
    }
    for name, adapter in expected.items():
        assert excluded[name] is None
        assert resolve_model(name, env)["reference"]["adapter"] == adapter
    assert not any(excluded[name] for name in ("nemotron-embed-vl-1b-v2", "albert-base-token-features"))


def test_profiles_whose_only_native_reference_is_vllm_are_excluded():
    # The family's independent native reference is a pinned vLLM snapshot, and AIPerf has no vLLM native backend.
    # Drop this test with the exclusion once AIPerf can serve that reference.
    from trtmc_aiperf_qual.selection import catalog

    profiles = {profile.name: profile for profile in catalog(REPOSITORY)}
    assert "vLLM" in profiles["nemotron-omni-nvfp4-text-image"].excluded
    assert profiles["nemotron-omni-nvfp4-native"].excluded is not None


def test_every_task_entry_serves_a_catalog_task():
    """A Task SDK rename leaves the old entry of config/tasks.yaml serving no catalog profile, and the renamed
    profiles without defaults (left out: no Task defaults): alias the old entry under the new name. A Task new to the
    catalog has no entry yet, and its profiles are left out with that reason."""
    import yaml

    from trtmc_benchmark.catalog import ManifestCatalog
    from trtmc_aiperf_qual.config import CONFIG_ROOT

    tasks = yaml.safe_load((CONFIG_ROOT / "tasks.yaml").read_text())["tasks"]
    used = {entry.model.task for entry in ManifestCatalog(REPOSITORY / "families").entries() if entry.model} & set(tasks)
    # An alias is the same entry: the old name stays as its YAML anchor.
    assert not [name for name, entry in tasks.items() if not any(entry is tasks[task] for task in used)]


def test_top1_near_tie_tolerance_is_opt_in():
    from trtmc_aiperf_plugins.accuracy import compare_top1

    candidate, reference = {"scores": [5.0, 5.001, 1.0]}, {"scores": [5.001, 5.0, 1.0]}
    assert not compare_top1(candidate, reference)[0]
    assert compare_top1(candidate, reference, tie_cosine=0.999)[0]
    assert not compare_top1({"scores": [0.0, 9.0, 0.0]}, {"scores": [9.0, 0.0, 0.0]}, tie_cosine=0.999)[0]
    assert compare_top1({"top_class": 2, "top_score": 1.0}, {"scores": [0.0, 1.0, 3.0]})[0]


def test_limit_suite_keeps_the_first_samples_under_a_new_key():
    from trtmc_aiperf_qual.suites import limit_suite

    suite = _suite([str(i) for i in range(20)])
    limited = limit_suite(suite, 10)
    assert [s["sample_id"] for s in limited.samples] == [str(i) for i in range(10)]
    assert limited.key != suite.key and limited.manifest["limited_to"] == 10
    assert limit_suite(suite, 50) is suite


def test_box_parity_accepts_nested_boxes():
    from trtmc_aiperf_plugins.accuracy import compare_boxes

    flat = {"boxes": [0.0, 0.0, 10.0, 10.0], "class_ids": [3], "scores": [0.9]}
    nested = {"boxes": [[0.2, 0.0, 10.0, 10.1]], "class_ids": [3], "scores": [0.8]}
    assert compare_boxes(flat, nested)[0]


def test_token_prefix_tolerance_is_opt_in():
    from trtmc_aiperf_plugins.accuracy import compare_token_exact

    candidate, reference = {"token_ids": list(range(20)) + [1]}, {"token_ids": list(range(20)) + [2]}
    assert not compare_token_exact(candidate, reference)[0]
    assert compare_token_exact(candidate, reference, min_prefix=8)[0]
    assert not compare_token_exact({"token_ids": [9, 1, 2]}, {"token_ids": [0, 1, 2]}, min_prefix=8)[0]


def test_equal_text_with_different_token_ids_is_opt_in():
    from trtmc_aiperf_plugins.accuracy import compare_token_exact

    candidate = {"token_ids": [1576, 10150], "text": "The largest"}
    reference = {"token_ids": [450, 10150], "text": "The largest"}
    assert not compare_token_exact(candidate, reference, min_prefix=8)[0]
    assert compare_token_exact(candidate, reference, min_prefix=8, accept_equal_text=True)[0]
    spaced = {"token_ids": [450, 13, 13, 10150], "text": "The\n\nlargest"}  # whitespace is output too
    assert not compare_token_exact(candidate, spaced, min_prefix=8, accept_equal_text=True)[0]


def test_answer_line_accepts_identical_tokens_with_different_rendering():
    from trtmc_aiperf_plugins.accuracy import compare_answer_line

    candidate = {"text": "<extra_id_0> B", "token_ids": [32099, 272]}
    reference = {"text": "B", "token_ids": [32099, 272]}
    ok, reason, _, _ = compare_answer_line(candidate, reference)
    assert ok and "rendering" in reason
    assert not compare_answer_line({"text": "C", "token_ids": [1]}, {"text": "B", "token_ids": [2]})[0]


def test_perf_output_check_falls_back_to_the_eager_reference():
    from trtmc_aiperf_qual.runner import output_check

    policy = {"output_grader": "parity_token_exact"}
    candidate = {"token_ids": [1, 2, 3]}
    references = {"eager": {"token_ids": [1, 2, 3]}, "compile": {"token_ids": [1, 9, 9]}}
    match, reason = output_check(policy, candidate, references, "compile")
    assert match and "eager reference" in reason
    assert not output_check(policy, candidate, {"eager": {"token_ids": [7]}, "compile": {"token_ids": [8]}}, "compile")[0]
    assert not output_check(policy, candidate, {"eager": {"token_ids": [7]}}, "eager")[0]


def test_perf_only_models_have_conversion_parity_as_their_accuracy():
    from trtmc_aiperf_qual.runner import CONVERSION_PARITY, conversion_parity, expected_suites

    model = {"accuracy_source": "none", "absolute": [], "supplementary": []}
    assert list(expected_suites(model)) == [CONVERSION_PARITY]
    perf = [{"reference_mode": "eager", "request": "catalog", "light": "white",
             "output_check": {"match": False, "reason": "token 3 differs"}},
            {"reference_mode": "eager", "request": "near-capacity", "light": "green", "output_check": {"match": True}},
            {"reference_mode": "compile", "request": "catalog", "light": "n/a", "output_check": {}}]
    [entry] = conversion_parity(perf)
    assert (entry["status"], entry["samples"], entry["passed"]) == ("fail", 2, 1)
    result = {"accuracy_source": "none", "accuracy": [entry], "performance": perf}
    assert judge.verdict(result, expected_suites=[CONVERSION_PARITY], expected_modes=2)["category"] == "acc-issue"
    assert conversion_parity([]) == []  # nothing compared: missing_results reports it


def test_a_task_without_an_accuracy_scheme_stays_an_error():
    from trtmc_aiperf_qual.runner import expected_suites, missing_results

    model = {"accuracy_source": "missing", "task": "image_features", "absolute": [], "supplementary": []}
    [entry] = missing_results(model, [], {})
    assert entry["suite"] == "accuracy-scheme" and entry["status"] == "error" and "image_features" in entry["error"]
    result = {"accuracy": [entry], "performance": [{"reference_mode": "eager", "light": "green"}]}
    assert judge.verdict(result, expected_suites=list(expected_suites(model)), expected_modes=1)["category"] == "error"


def test_perf_only_models_and_informational_entries():
    perf = [{"reference_mode": "eager", "light": "green"}]
    perf_only = judge.verdict({"accuracy_source": "none", "accuracy": [], "performance": perf},
                              expected_suites=[], expected_modes=1)
    assert (perf_only["acc"], perf_only["category"]) == ("n/a", "pass")
    # Informational entries (pixel parity, a retired check) are reported, never judged.
    informational = judge.verdict({"accuracy": [{"suite": "geneval", "status": "pass"},
                                                {"suite": "replay-parity", "status": "fail", "informational": True}],
                                   "performance": perf}, expected_suites=["geneval"], expected_modes=1)
    assert (informational["acc"], informational["category"]) == ("pass", "pass")


def test_errors_in_a_suite_make_the_accuracy_an_error():
    verdict = judge.verdict({"accuracy": [{"suite": "a", "status": "pass"}, {"suite": "b", "status": "error"}],
                             "performance": [{"reference_mode": "eager", "light": "green"}]},
                            expected_suites=["a", "b"], expected_modes=1)
    assert (verdict["acc"], verdict["category"]) == ("error", "error")


def test_wer_ignores_markup_tags():
    from trtmc_aiperf_plugins.accuracy import word_error_rate

    assert word_error_rate("Concord returned to its place.", "Concord returned to its place. <en-US>") == 0.0


def test_sampled_perf_requests_compare_generated_length():
    from trtmc_aiperf_qual.runner import output_check, sampled_request

    assert sampled_request({"temperature": 0.7, "top_k": 50}) and not sampled_request({"temperature": 1.0, "top_k": 1})
    policy = {"output_grader": "parity_token_exact"}
    refs = {"eager": {"token_ids": [5, 6, 7]}}
    assert output_check(policy, {"token_ids": [1, 2, 3]}, refs, "eager", sampled=True)[0]
    assert not output_check(policy, {"token_ids": [1, 2]}, refs, "eager", sampled=True)[0]


def test_requests_with_top_k_one_are_greedy():
    from trtmc_aiperf_qual.runner import sampled_request

    assert not sampled_request({"temperature": 1.0, "top_k": 1})  # Qwen2.5-VL's catalog request
    assert not sampled_request({"do_sample": True, "top_k": 1})
    assert sampled_request({"do_sample": True}) and sampled_request({"temperature": 0.7})


def _environment(tmp_path=None):
    from trtmc_aiperf_qual.config import Environment

    return Environment({"repo": str(REPOSITORY),
                        **({"data_root": str(tmp_path), "media_root": str(tmp_path / "media")} if tmp_path else {})})


def _manifest(path, text):
    import hashlib

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def test_tsv_manifests_and_nested_file_fields(tmp_path):
    from trtmc_aiperf_qual.suites import build_suite

    digest = _manifest(tmp_path / "parti/p.tsv", "Prompt\tCategory\na red cube\tBasic\na blue ball\tBasic\n")
    suite = build_suite({"suite": "p", "version": 1, "selection": {"method": "first", "count": 2},
                         "source": {"kind": "json_manifest", "path": "parti/p.tsv", "sha256": digest},
                         "fields": {"Prompt": "prompt"}}, _environment(tmp_path))
    assert [sample["request"]["prompt"] for sample in suite.samples] == ["a red cube", "a blue ball"]

    (tmp_path / "ocr/images").mkdir(parents=True)
    (tmp_path / "ocr/images/a.jpg").write_bytes(b"jpg")
    record = {"id": "a", "question": "What text?", "media": [{"type": "image", "path": "images/a.jpg"}]}
    digest = _manifest(tmp_path / "ocr/d.json", json.dumps({"samples": [record]}))
    suite = build_suite({"suite": "o", "version": 1, "selection": {"method": "first", "count": 1},
                         "source": {"kind": "json_manifest", "path": "ocr/d.json", "sha256": digest,
                                    "records": "samples", "file_fields": ["media.0.path"]},
                         "fields": {"media.0.path": "image_path", "question": "prompt"}}, _environment(tmp_path))
    request = suite.samples[0]["request"]
    assert request["prompt"] == "What text?"
    # The image is kept once in the media store; the request names it by digest.
    assert request["image_path"] == {"$file": {"suffix": ".jpg", "sha256": hashlib.sha256(b"jpg").hexdigest()}}


def test_etth1_windows_follow_the_declared_window(tmp_path):
    from trtmc_aiperf_qual.suites import build_suite

    rows = "\n".join(f"2016-07-01 {i:05d},{i}.0,{-i}.0" for i in range(400))
    digest = _manifest(tmp_path / "ETTh1/ETTh1.csv", "date,HUFL,OT\n" + rows + "\n")
    window = {"columns": ["HUFL", "OT"], "context_length": 8, "stride": 4, "test_target_start": 300,
              "test_end": 380, "frequency": 0}
    definition = {"suite": "etth1", "version": 1, "selection": {"method": "first", "count": 3},
                  "source": {"kind": "etth1_windows", "path": "ETTh1/ETTh1.csv", "sha256": digest,
                             "seed": 20260715, "window": window}}
    first = build_suite(definition, _environment(tmp_path))
    assert first.samples == build_suite(definition, _environment(tmp_path)).samples  # seeded
    request = first.samples[0]["request"]
    assert len(request["past_values"]) == 16 and request["observed_mask"] == [1.0] * 16 and request["frequency"] == 0
    start = int(request["past_values"][0])
    assert request["past_values"][:4] == [start, -start, start + 1, -(start + 1)]  # row-major [time, channel]
    assert 300 - 8 <= start <= 380 - 8


def test_suites_can_take_the_catalog_request_as_their_base(tmp_path, monkeypatch):
    from trtmc_aiperf_qual import suites

    monkeypatch.setattr(suites, "_catalog_testcase_records", lambda source, environment: [
        {"id": "catalog", "request": {"prompt": "a cat", "num_steps": 28, "seed": 42}}])
    suite = suites.build_suite({"suite": "p", "version": 1, "base_profile": "flux-2-dev",
                                "selection": {"method": "first", "count": 2},
                                "source": {"kind": "inline", "records": [{"id": "1", "p": "a red cube"},
                                                                         {"id": "2", "p": "a blue ball"}]},
                                "fields": {"p": "prompt"}}, _environment())
    assert [sample["request"] for sample in suite.samples] == [
        {"prompt": "a red cube", "num_steps": 28, "seed": 42}, {"prompt": "a blue ball", "num_steps": 28, "seed": 42}]


def test_the_etth1_benchmark_follows_the_model_window():
    from trtmc_aiperf_qual.models import resolve_model

    timesfm = resolve_model("timesfm-2.0-500m-official", _environment())
    # ETTh1 windows in the model's columns, context, and horizon (config/models), every 24 hours of the test range.
    window = timesfm["absolute"][0]["suite_definition"]["source"]["window"]
    assert (window["context_length"], window["prediction_length"], window["stride"]) == (2048, 128, 24)
    assert (window["test_target_start"], window["test_end"]) == (11520, 14400)


def test_quantized_candidates_get_the_benchmarks_quantization_gate():
    from trtmc_aiperf_qual.models import resolve_model

    fp8 = resolve_model("qwen3-0.6b-fp8", _environment())
    assert fp8["candidate"]["quantization"] == "fp8"
    assert [(item["suite"], item["gate"]) for item in fp8["absolute"]] == [
        ("mmlu-0shot", {"margin": 2.0})]


def test_a_quantized_profile_is_qualified_as_its_models_highest_precision_profile(tmp_path):
    from types import SimpleNamespace

    from trtmc_aiperf_qual.models import qualified_as

    def entry(name, family="f", task="t", **manifest):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"name": name, **manifest}))
        return SimpleNamespace(model=SimpleNamespace(family=family, task=task, manifest_path=path))

    entries = {"m-nvfp4": entry("m-nvfp4", precision="fp16", quantization="nvfp4"),
               "m-fp8": entry("m-fp8", precision="fp16", quantization="fp8"),
               "m": entry("m", precision="fp16"), "m-bf16": entry("m-bf16", precision="bf16"),
               "m-topp": entry("m-topp", precision="fp32"),  # another model: its name differs beyond precision
               "m-fp32": entry("m-fp32", task="other", precision="fp32"),  # another Task
               "x-fp8": entry("x-fp8", precision="fp16", quantization="fp8"),
               "y-nvfp4": entry("y-nvfp4", precision="fp16", quantization="nvfp4"),
               "y-fp8": entry("y-fp8", precision="fp16", quantization="fp8")}
    assert qualified_as("m-nvfp4", entries) == qualified_as("m-fp8", entries) == "m-bf16"
    assert qualified_as("m", entries) == "m"  # not quantized: its own configuration
    assert qualified_as("x-fp8", entries) == "x-fp8"  # nothing ranks higher
    assert qualified_as("y-nvfp4", entries) == "y-fp8"  # the highest precision there is, quantized too
    entries["m-int4-awq"] = entry("m-int4-awq", precision="fp16", quantization="int4_awq")
    assert qualified_as("m-int4-awq", entries) == "m-bf16"  # both name parts name the quantization
    from trtmc_aiperf_qual.models import highest_precision_sibling

    # An unquantized precision variant is not qualified as its sibling, but can take its sibling's configuration.
    assert highest_precision_sibling("m", entries) == "m-bf16"
    assert highest_precision_sibling("m-bf16", entries) == "m-bf16"  # nothing ranks higher


def test_only_the_profiles_own_suffix_marks_an_l0_or_regression_variant():
    from trtmc_aiperf_qual.models import smoke_variant

    assert smoke_variant("qwen3-0.6b-regression-native-kv-chunked-prefill", "Qwen/Qwen3-0.6B")
    assert smoke_variant("cosmos3-nano-l0", "nvidia/Cosmos3-Nano") and smoke_variant("ltx-video-fp8-l0", "")
    # A regression model, not a regression variant: the word is its checkpoint's name.
    assert not smoke_variant("patchtst-etth1-regression-distribution",
                             "ibm-research/patchtst-etth1-regression-distribution")


def test_quantized_profiles_take_their_bases_native_reference_and_benchmarks():
    from trtmc_aiperf_qual.models import resolve_model

    environment = _environment()
    # A pre-quantized checkpoint: the native reference loads the base's checkpoint, in the base's environment.
    fp8, base = resolve_model("nemotron-h-nano-9b-fp8", environment), resolve_model("nemotron-h-nano-9b", environment)
    manifest = json.loads((REPOSITORY / "families/nemotron_h/tests/manifests/nemotron-h-nano-9b.json").read_text())
    assert fp8["qualified_as"] == "nemotron-h-nano-9b" and "qualified_as" not in base
    assert (fp8["reference"]["model"], fp8["reference"]["revision"]) == (manifest["hf_id"], manifest["hf_revision"])
    assert fp8["reference"]["requirements"] == base["reference"]["requirements"] and fp8["reference"]["trust_remote_code"]
    assert fp8["candidate"]["checkpoint"] == "nvidia/NVIDIA-Nemotron-Nano-9B-v2-FP8"
    assert [(item["suite"], item["endpoint"]) for item in fp8["absolute"]] == [
        (item["suite"], item["endpoint"]) for item in base["absolute"]]
    assert [item["gate"] for item in fp8["absolute"]] == [{"margin": 2.0}]  # the quantization gate
    # Its own catalog request is a completion: it still answers the benchmarks on its base's chat route.
    qwen = resolve_model("qwen3-0.6b-fp8", environment)
    assert [item["endpoint"] for item in qwen["absolute"]] == [
        item["endpoint"] for item in resolve_model("qwen3-0.6b-fp16", environment)["absolute"]] == ["chat"]
    # The same checkpoint quantized by TRTMC: the base's own native pipeline on the profile's pinned checkpoint.
    canary = resolve_model("canary-1b-v2-fp8", environment)
    assert canary["qualified_as"] == "canary-1b-v2" and "model" not in canary["reference"]
    assert canary["reference"]["adapter"] == "families/canary/reference/adapter.py"
    assert canary["reference"]["revision"] == canary["candidate"]["revision"]
    # The base's candidate settings stay its own. PersonaPlex FP8 quantizes its base's checkpoint at build time and
    # names the base's prepared model directory itself, so both bundles hold the benchmark's system prompt.
    personaplex, base = resolve_model("personaplex-7b-fp8", environment), resolve_model("personaplex-7b", environment)
    assert personaplex["reference"]["adapter"] == base["reference"]["adapter"]
    assert personaplex["candidate"]["bundle"] == "personaplex-7b-fp8/personaplex-7b-fp8.bundle"
    assert personaplex["candidate"]["model_directory"] == base["candidate"]["model_directory"]
    assert personaplex["candidate"]["quantization"] == "fp8"
    # Without an unquantized profile, the highest precision there is.
    nvfp4 = resolve_model("llama-3.1-8b-nvfp4", environment)
    assert (nvfp4["qualified_as"], nvfp4["reference"]["model"]) == ("llama-3.1-8b-fp8", "nvidia/Llama-3.1-8B-Instruct-FP8")
    assert "qualified_as" not in resolve_model("llama-3.1-8b-fp8", environment)
    # The only profile of its model: its definition names the BF16 original and an environment that loads it.
    muse = resolve_model("muse-glimmer-nvfp4", environment)
    assert "qualified_as" not in muse and muse["reference"]["model"] == "meta-models/Muse-Glimmer-30B"
    assert muse["reference"]["revision"] == "cec94fcfd6512f2cfe708138c32533b346ea4f69"
    assert muse["reference"]["requirements"] == "families/muse_glimmer/tests/requirements.txt"


def test_stable_diffusion_uses_explicit_controls_on_its_actual_request(tmp_path):
    import sys

    from trtmc_aiperf_qual.config import Environment
    from trtmc_aiperf_qual.models import resolve_model
    from trtmc_aiperf_qual.suites import build_suite, unstated_defaults

    environment = Environment({**_environment().values, "serve_python": sys.executable, "data_root": str(tmp_path)})
    model = resolve_model("stable-diffusion-v1-5", environment)
    suite = build_suite(model["performance"]["suite"], environment)
    request = suite.samples[0]["request"]
    assert request["num_steps"] == 10 and request["cfg_scale"] == request["guidance_scale"] == 7.5
    assert not unstated_defaults(request)


def test_wan22_states_the_negative_prompt_its_runtime_would_substitute():
    """TRTMC's Wan 2.2 runtime replaces an empty negative prompt with the official one; Diffusers encodes "".
    Every suite built on the catalog request must state it so both sides denoise with the same guidance."""
    from trtmc_aiperf_qual.models import model_suite, resolve_model

    model = resolve_model("wan22-ti2v-5b", _environment())
    stated = model["catalog_request"]["negative_prompt"]
    assert stated.strip()  # left empty, each side would apply its own default
    assert model_suite("vbench-objects-20", model)["request"]["negative_prompt"] == stated
    assert model["performance"]["suite"]["request"]["negative_prompt"] == stated


def test_rwkv_qualification_build_and_selection_use_the_same_capacity():
    from trtmc_aiperf_qual.models import resolve_model

    model = resolve_model("rwkv-169m", _environment())
    assert model["candidate"]["build"]["max_sequence_length"] == model["candidate"]["max_sequence_length"] == 256
    assert model["candidate"]["bundle"].startswith("rwkv-169m-qual/")


def test_timing_reference_precision_can_differ_from_the_candidate_precision():
    from trtmc_aiperf_qual.runner import timing_precisions

    # A native model with no valid output at the candidate precision is timed at the declared one alone.
    declared = {"perf_precision": "fp16", "precision": "fp32", "timing_precision": "bf16"}
    assert timing_precisions(declared) == ["bf16"]
    assert timing_precisions({"perf_precision": "fp16", "precision": "fp32"}) == ["fp16", "fp32"]


def test_report_reference_names_the_precision_the_native_model_ran_at():
    from trtmc_aiperf_qual.runner import reported_reference

    reference = {"backend": "reference", "perf_precision": "fp16", "precision": "fp32", "timing_precision": None}
    accuracy = [{"suite": "encoder-parity", "native": {"backend": "reference", "precision": "fp16", "mode": "eager"}}]
    reported = reported_reference(reference, [], accuracy)
    assert reported["precision"] == "fp16" and reported["fallback_precision"] == "fp32"
    timed = [{"reference": {"precision": "fp32", "precision_fallback": "fp16 failed"}}]
    assert reported_reference(reference, timed, accuracy)["precision"] == "fp32"  # as timed, after a fallback
    assert reported_reference(reference, [], [])["precision"] == "fp16"  # nothing ran: the first it would time at


def test_always_sampling_tts_models_compare_duration_in_perf():
    from trtmc_aiperf_qual.models import resolve_model

    for profile in ("bark-small", "bark-large", "magpie-tts-357m"):
        model = resolve_model(profile, _environment())
        assert [check["check"] for check in model["supplementary"]] == ["tts_intelligibility"]
        assert model["performance"]["output_grader_params"]["max_log_spectral_distance"] > 100


def test_a_missing_mandatory_result_is_an_error_even_when_other_checks_add_rows():
    from trtmc_aiperf_qual.runner import expected_suites, informational_suites, missing_results

    model = {"family": "flux", "absolute": [{"suite": "mmlu-0shot"}],
             "supplementary": [{"check": "replay_parity", "latent_replay_families": ["flux"]},
                               {"check": "geneval", "only_families": ["flux"]}]}
    assert expected_suites(model) == {"mmlu-0shot": "candidate", "replay-parity": "replay_parity", "geneval": "geneval"}
    produced = [{"suite": "geneval", "status": "pass"}, {"suite": "replay-parity", "status": "pass"}]
    errors = {"candidate": "RuntimeError: startup failed"}
    missing = missing_results(model, produced, errors)
    assert [(m["suite"], m["status"]) for m in missing] == [("mmlu-0shot", "error")]
    assert "startup failed" in missing[0]["error"]
    lights = [{"reference_mode": "eager", "light": "green"}]
    assert judge.verdict({"accuracy": produced, "performance": lights}, expected_suites=list(expected_suites(model)),
                         expected_modes=1)["category"] == "error"
    assert judge.verdict({"accuracy": produced + missing, "performance": lights},
                         expected_suites=list(expected_suites(model)), expected_modes=1)["acc"] == "error"
    other = {**model, "family": "minimax"}  # no caller latents (and not a GenEval family): neither expected
    assert set(expected_suites(other)) == {"mmlu-0shot"}
    # The pixel parity under latent replay is reported only; GenEval decides.
    informational = {**model, "supplementary": [{**model["supplementary"][0], "informational": True},
                                                model["supplementary"][1]]}
    assert expected_suites(informational) == {"mmlu-0shot": "candidate", "geneval": "geneval"}
    assert informational_suites(informational) == {"replay-parity"}


def test_incomplete_perf_runs_and_missing_exports_are_errors_not_lights():
    from types import SimpleNamespace

    from trtmc_aiperf_qual.runner import run_completeness

    ok = {"status": 200, "metadata": {}}
    partial = SimpleNamespace(raw_records=lambda: [ok] + [{"status": 500, "metadata": {}}] * 19)
    assert run_completeness(partial, 20) == "1 of 20 requests succeeded (failed with status 500)"
    assert run_completeness(SimpleNamespace(raw_records=lambda: [ok] * 20), 20) is None
    assert "19 of 20" in run_completeness(SimpleNamespace(raw_records=lambda: [ok] * 19), 20)
    fast = {"p50_ms": 1.0, "ci_percent": 0.0, "aggregation": "mean", "per_run_p50_ms": [1.0, 1.0, 1.0], "work": [[]]}
    slow = {"p50_ms": 2.0, "ci_percent": 0.0, "aggregation": "mean", "per_run_p50_ms": [2.0, 2.0, 2.0], "work": [[]]}
    common = dict(margin_percent=5, max_ci_percent=5, outputs_match=True, output_reason="identical")
    broken = judge.judge_performance({**fast, "incomplete": "run_01: 1 of 20 requests succeeded"}, slow, **common)
    assert broken["light"] == "error" and "1 of 20" in broken["reasons"][0]
    assert judge.judge_performance({"p50_ms": None}, slow, **common)["light"] == "error"
    late = judge.judge_performance({**fast, "exit_note": "AIPerf exited 1 after all requests succeeded"}, slow, **common)
    assert late["light"] == "green" and "exited 1" in late["notes"][0]
    result = {"accuracy": [{"suite": "s", "status": "pass"}],
              "performance": [{"reference_mode": "eager", "light": broken["light"]}]}
    assert judge.verdict(result, expected_suites=["s"], expected_modes=1)["category"] == "error"


def test_a_side_settles_on_its_request_before_the_first_timed_run(tmp_path, monkeypatch):
    """Short requests: the timed request is sent back to back for settle_s before run_01 (a fresh server times
    them slower at first); the slow classes do not settle."""
    from types import SimpleNamespace

    import yaml

    from trtmc_aiperf_qual import absolute, runner
    from trtmc_aiperf_qual.models import LARGE_MODEL_MEASUREMENT
    from trtmc_aiperf_qual.suites import single_request_suite

    clock, events = [0.0], []

    def probe(service, operation, request, timeout_s):
        assert timeout_s == 60  # each settling request within the run deadline
        events.append(("settle", request["text"]))
        clock[0] += 3.0  # each settling request takes 3 s

    body = json.dumps({"trtmc_timing": {"model_call_ms": 2.0}, "trtmc_observation": {"label": 1}})
    record = {"status": 200, "metadata": {"request_start_ns": 0, "request_end_ns": 3_000_000}, "responses": [{"text": body}]}

    def aiperf(environment, out, arguments, timeout_s):
        events.append(("run", out.name))
        return SimpleNamespace(raw_records=lambda: [record] * 2, exit_code=0, directory=out)

    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(absolute, "_probe", probe)
    monkeypatch.setattr(runner, "run_aiperf", aiperf)
    monkeypatch.setattr(runner, "gpu_busy_percent", lambda: 0.0)
    monkeypatch.setattr(absolute, "run_timeout", lambda environment, model: 60)
    suite = single_request_suite("s", {"text": "x"}, {})
    service, model = {"url": "http://127.0.0.1:1"}, {"operation": "classify"}
    measurement = {"settle_s": 10, "warmup": 3, "requests": 2, "runs": 2}
    _, stats = runner._perf_run(None, service, model, suite, measurement, tmp_path / "t", "mean")
    assert events == [("settle", "x")] * 4 + [("run", "run_01"), ("run", "run_02")]  # 0, 3, 6, 9 s < 10 s
    assert stats["settle_requests"] == 4 and stats["p50_ms"] == 2.0
    events.clear()
    _, stats = runner._perf_run(None, service, model, suite, {**measurement, "settle_s": 0}, tmp_path / "u", "mean")
    assert events == [("run", "run_01"), ("run", "run_02")] and "settle_requests" not in stats

    tasks = yaml.safe_load((Path(__file__).parents[1] / "config" / "tasks.yaml").read_text())
    assert tasks["defaults"]["performance"]["measurement"]["settle_s"] == 10
    slow = [entry["performance"]["measurement"] for entry in tasks["tasks"].values()
            if "measurement" in (entry.get("performance") or {})]
    assert slow and all(item["settle_s"] == 0 for item in slow) and LARGE_MODEL_MEASUREMENT["settle_s"] == 0


def test_a_large_checkpoint_takes_its_class_and_keeps_the_profile_measurement(tmp_path, monkeypatch):
    """The large-checkpoint class replaces the Task's measurement before the profile's own settings apply."""
    import shutil

    from trtmc_aiperf_qual import models
    from trtmc_aiperf_qual.config import Environment

    root = tmp_path / "config"
    shutil.copytree(Path(__file__).parents[1] / "config", root)
    environment = Environment({"repo": str(REPOSITORY)})
    monkeypatch.setattr(models, "checkpoint_bytes", lambda *args: 17 * 2**30)
    measurement = lambda: models.resolve_model("albert-base", environment, root)["performance"]["measurement"]  # noqa: E731
    assert measurement() == models.LARGE_MODEL_MEASUREMENT
    (root / "models" / "albert-base.yaml").write_text("performance: {measurement: {settle_s: 20}}\n")
    assert measurement() == {**models.LARGE_MODEL_MEASUREMENT, "settle_s": 20}
    (root / "models" / "albert-base.yaml").write_text("performance: {measurement: {requests: 3}}\n")
    assert measurement() == {**models.LARGE_MODEL_MEASUREMENT, "requests": 3}  # still the class, not the default
    monkeypatch.setattr(models, "checkpoint_bytes", lambda *args: 2**30)
    assert measurement()["settle_s"] == 10 and measurement()["requests"] == 3


def test_one_checkpoint_serves_the_bundle_and_the_reference():
    from trtmc_aiperf_qual.config import Environment
    from trtmc_aiperf_qual.models import resolve_model

    environment = Environment({"repo": str(REPOSITORY)})
    albert = resolve_model("albert-base", environment)
    manifest = json.loads((REPOSITORY / "families/albert/tests/manifests/albert-base.json").read_text())
    assert albert["candidate"]["revision"] == albert["reference"]["revision"] == manifest["hf_revision"]
    assert albert["candidate"]["bundle"] == "albert-base/albert-base.bundle" and not albert["candidate"]["build"]
    k2 = resolve_model("k2-horizon-7b-uno", environment)  # the adapter's native model is its base checkpoint
    assert (k2["reference"]["model"], k2["reference"]["revision"]) == (
        "IFM/K2-Horizon-7B", "586b03f0fd1fbbf2f13eeafc33749e95ae34dd10")
    assert k2["reference"]["trust_remote_code"] and k2["reference"]["requirements"].endswith("k2_horizon_uno/requirements.txt")


def test_rejudging_reports_results_the_configuration_no_longer_asks_for(tmp_path, monkeypatch):
    import json

    from trtmc_aiperf_qual import cli

    model = {"catalog_profile": "demo", "task": "text_generation", "supplementary": [],
             "accuracy_source": "absolute", "absolute": [{"suite": "mmlu-0shot", "gate": {"margin": 1.0}}],
             "performance": {"reference_modes": ["eager"]}}
    perf = {"reference_mode": "eager", **judge.judge_performance(
        {"p50_ms": 1.0, "ci_percent": 0.0, "per_run_p50_ms": [1.0, 1.0], "work": [[]]},
        {"p50_ms": 2.0, "ci_percent": 0.0, "per_run_p50_ms": [2.0, 2.0], "work": [[]]}, margin_percent=5, max_ci_percent=5,
        outputs_match=True, output_reason="identical")}
    accuracy = [{"suite": "mmlu-0shot", "source": "absolute", "status": "pass"},
                {"suite": "clip-alignment", "source": "task", "status": "fail"}]  # a retired check
    (tmp_path / "model.json").write_text(json.dumps(model))
    (tmp_path / "report.json").write_text(json.dumps({"model": "demo", "task": "text_generation", "accuracy": accuracy,
                                                      "performance": [perf], "provenance": {}}))
    monkeypatch.setattr(cli, "recheck_output", lambda *args: None)
    cli.rejudge_reports([tmp_path])
    after = json.loads((tmp_path / "report.json").read_text())
    retired = next(item for item in after["accuracy"] if item["suite"] == "clip-alignment")
    assert retired["informational"] and after["verdict"]["category"] == "pass"
    original = json.loads((tmp_path / "report.original.json").read_text())  # the run's own report is kept
    assert "verdict" not in original and after["rejudged"]["original"] == "report.original.json"
    cli.rejudge_reports([tmp_path])
    assert "verdict" not in json.loads((tmp_path / "report.original.json").read_text())  # never overwritten
    smoke = {**after, "mode": "smoke"}
    (tmp_path / "report.json").write_text(json.dumps(smoke))
    cli.rejudge_reports([tmp_path])
    assert json.loads((tmp_path / "report.json").read_text())["verdict"]["category"] == "smoke-pass"


def test_a_new_run_sets_the_previous_directory_aside_so_its_pass_cannot_stand(tmp_path, monkeypatch):
    import json
    import sys

    from trtmc_aiperf_qual import campaign
    from trtmc_aiperf_qual.config import Environment

    existing = tmp_path / "results" / "demo"
    existing.mkdir(parents=True)
    (existing / "report.json").write_text(json.dumps({"task": "t", "started": 1, "verdict": {"category": "pass"}}))
    monkeypatch.setattr(campaign, "reference_python", lambda environment, model: sys.executable)
    monkeypatch.setattr(campaign, "prefetch", lambda environment, model: None)
    monkeypatch.setattr(campaign.bundles, "ensure_bundle",
                        lambda *args: {"status": "failed", "reason": "new build failed"})
    model = {"model": "demo", "catalog_profile": "demo", "task": "t", "reference": {}, "candidate": {}}
    assert campaign.run_one(Environment({}), model, existing)["category"] == "build-failed"
    assert campaign.collect([tmp_path / "results"])[0]["demo"]["category"] == "build-failed"
    assert campaign._finished(existing) == "build-failed"
    kept = [path for path in (tmp_path / "results").iterdir() if campaign.KEPT_ASIDE.search(path.name)]
    assert len(kept) == 1 and (kept[0] / "report.json").is_file()  # the old evidence is kept, not shown


def test_a_phase_past_its_deadline_runs_once_more_and_its_error_is_kept_on_resume(tmp_path):
    """A run past its deadline fails its phase, which runs once more; failing again, the
    profile is an error, a result a resumed run-all keeps."""
    from trtmc_aiperf_qual import campaign, runner

    attempts = []

    def hung():
        attempts.append(1)
        raise TimeoutError("AIPerf run past its deadline")

    phases = runner._Phases(tmp_path)
    assert phases.run("absolute_native", hung, retries=runner.PHASE_RETRIES) is None
    assert len(attempts) == 2 and "TimeoutError" in phases.errors["absolute_native"]
    out = tmp_path / "profile"
    out.mkdir()
    (out / "report.json").write_text(json.dumps({"verdict": {"category": "error"}}))
    assert campaign._finished(out) == "error"


def test_box_parity_holds_matched_boxes_to_their_confidence():
    from trtmc_aiperf_plugins.accuracy import compare_boxes

    boxes = {"boxes": [[0, 0, 10, 10], [20, 20, 30, 30]], "class_ids": [1, 2]}
    assert compare_boxes({**boxes, "scores": [0.99, 0.51]}, {**boxes, "scores": [0.98, 0.52]})[0]
    swapped = compare_boxes({**boxes, "scores": [0.99, 0.51]}, {**boxes, "scores": [0.51, 0.99]})
    assert not swapped[0] and "max score difference 0.480" in swapped[1]
    assert compare_boxes(boxes, boxes)[0]  # observations without scores: boxes and classes only


def test_stratified_selection_takes_every_class_first_in_record_order():
    from trtmc_aiperf_qual.suites import select

    records = [{"id": f"{label}-{index}", "label": label} for label in range(10) for index in range(3)]
    picked = select(records, {"method": "stratified", "field": "label", "count": 10})
    assert [record["id"] for record in picked] == [f"{label}-0" for label in range(10)]


def test_stated_catalog_controls_reach_every_suite_built_on_the_catalog_request():
    from trtmc_aiperf_qual.models import _suite

    stated = {"guidance_scale": 4.5, "cfg_scale": 4.5}
    assert _suite("catalog", "pixart", stated)["request"] == stated
    on_catalog = _suite({"suite": "geneval", "base": "catalog", "request": {"cfg_scale": 7.0}}, "pixart", stated)
    assert on_catalog["base_profile"] == "pixart" and on_catalog["request"] == {"guidance_scale": 4.5, "cfg_scale": 7.0}
    dataset = _suite({"suite": "mmlu", "source": {"kind": "hf_dataset"}}, "pixart", stated)
    assert "request" not in dataset  # a suite not built on the catalog request is left alone


def test_smoke_fails_when_the_verdict_reports_an_error():
    from trtmc_aiperf_qual.runner import smoke_verdict

    result = {"accuracy": [{"suite": "s", "status": "pass"}], "performance": [], "errors": {},
              "verdict": {"acc": "pass", "perf": "error", "category": "error"}}
    verdict = smoke_verdict(result)
    assert verdict["category"] == "smoke-fail" and verdict["failing"] == ["verdict perf: error"]


def test_a_sub_millisecond_request_runs_long_enough_for_a_stable_median():
    from trtmc_aiperf_qual import runner

    measurement = {"requests": 12, "min_run_s": 1.0}
    assert runner.requests_per_run(measurement, settled=4000, settle_s=10) == 400  # 2.5 ms a request
    assert runner.requests_per_run(measurement, settled=200000, settle_s=10) == runner.MAX_RUN_REQUESTS
    assert runner.requests_per_run(measurement, settled=20, settle_s=10) == 12  # slow requests keep the count
    assert runner.requests_per_run({"requests": 12}, settled=4000, settle_s=10) == 12
    assert runner.requests_per_run(measurement, settled=0, settle_s=0) == 12
    assert runner._audio_seconds({"audio_digest": {"seconds": 13.7}}) == 13.7 and runner._audio_seconds({}) is None


def test_sampled_speech_is_valid_by_its_median_duration_not_each_utterance():
    from trtmc_aiperf_qual.intelligibility import validity

    problems = [{"sample_id": str(index)} for index in range(4)]
    sound = lambda seconds: {"finite": True, "dbfs": -20.0, "seconds": seconds}  # noqa: E731
    native = [sound(6.0), sound(14.0), sound(5.0), sound(6.0)]
    sampled = validity(problems, [sound(13.6), sound(5.3), sound(5.0), sound(6.2)], native)  # two run to the limit
    assert sampled["status"] == "pass" and "2 of 4 sentences beyond" in sampled["notes"][0]
    halved = validity(problems, [sound(2.0), sound(4.0), sound(2.0), sound(2.0)], native)
    assert halved["status"] == "fail" and "median duration ratio 0.33" in halved["reasons"][0]
    silent = validity(problems, [{"finite": True, "dbfs": -80.0, "seconds": 6.0}, *map(sound, (14, 5, 6))], native)
    assert silent["status"] == "fail" and silent["passed"] == 3
    unpaired = validity(problems, [sound(6.0)] * 4, [{"finite": True, "dbfs": -1000.0, "seconds": 0.0}, None, None, None])
    assert unpaired["status"] == "error" and "no sentence with both" in unpaired["error"]  # no duration evidence
    assert validity([], [], [])["status"] == "error"


def test_silence_the_native_model_shares_is_reported_not_failed():
    from trtmc_aiperf_qual.intelligibility import validity

    problems = [{"sample_id": "same-request"}, {"sample_id": "voiced"}]
    quiet = {"finite": True, "dbfs": -56.58, "seconds": 6.69}
    native_quiet = {"finite": True, "dbfs": -56.52, "seconds": 6.69}
    good = {"finite": True, "dbfs": -20.0, "seconds": 6.69}
    shared = validity(problems, [quiet, good], [native_quiet, good])
    assert shared["status"] == "pass" and shared["passed"] == 2 and not shared["failures"]
    assert "1 of 2 sentences silent on both sides (the model's own output): same-request" in shared["notes"]
    # TRTMC silent where the native model speaks is still a failure, reported with the native baseline.
    alone = validity(problems, [quiet, good], [good, good])
    assert alone["status"] == "fail" and alone["passed"] == 1
    assert alone["failures"][0]["explanation"] == "silent (-56.6 dBFS)" and alone["failures"][0]["native_audio"] == good
    # Native silence never excuses missing or non-finite TRTMC audio.
    broken = validity(problems, [{"finite": False, "dbfs": None, "seconds": 6.69}, good], [native_quiet, good])
    assert broken["status"] == "fail" and broken["failures"][0]["explanation"] == "non-finite samples"
    assert validity(problems, [None, good], [native_quiet, good])["status"] == "fail"
    # Empty audio is not silence: it fails even where the native model is quiet.
    empty = validity(problems, [{"finite": True, "dbfs": -1000.0, "seconds": 0.0}, good], [native_quiet, good])
    assert empty["status"] == "fail" and empty["failures"][0]["explanation"] == "empty audio"
    assert not any("silent on both sides" in note for note in empty["notes"])
    # Native validity is evidence, not an additional absolute-quality floor.
    assert validity(problems[:1], [good], [native_quiet])["status"] == "pass"


def test_reports_label_a_timing_normalized_per_audio_second(tmp_path):
    from trtmc_aiperf_qual import report_html
    from trtmc_aiperf_qual.report import write_report

    side = {"p50_ms": 40.0, "ci_percent": 1.0, "unit": "ms per audio second"}
    item = {"reference_mode": "eager", "light": "green", "candidate": side, "reference": {**side, "p50_ms": 90.0},
            "speedup": 2.25}
    write_report(tmp_path, {"model": "m", "provenance": {}, "performance": [item]})
    assert "| 40.000 per audio second |" in (tmp_path / "report.md").read_text()
    assert "40.000 per audio second</td><td>90.000 per audio second" in report_html._performance([item])


def test_a_profile_configuration_adds_an_outlier_allowance_to_a_shared_benchmark_gate(tmp_path):
    from trtmc_aiperf_qual.models import deep_merge, profile_override

    definition = tmp_path / "config" / "models" / "enc.yaml"
    definition.parent.mkdir(parents=True)
    definition.write_text("benchmarks:\n  encoder_parity:\n"
                          "    gate: {outliers: {max_fraction: 0.01, gate: {max_relative_l2: 0.04}}}\n")
    shared = {"encoder_parity": {"metric": "vector_parity", "gate": {"min_cosine": 0.999, "max_relative_l2": 0.02}}}
    override = profile_override("enc", root=tmp_path / "config")
    gate = deep_merge(shared, override["benchmarks"])["encoder_parity"]["gate"]
    assert gate == {"min_cosine": 0.999, "max_relative_l2": 0.02,
                    "outliers": {"max_fraction": 0.01, "gate": {"max_relative_l2": 0.04}}}


def test_reports_name_the_tolerated_outliers(tmp_path):
    from trtmc_aiperf_qual import report_html
    from trtmc_aiperf_qual.report import write_report

    item = {"suite": "encoder-parity", "source": "absolute", "benchmark": "vector_parity", "status": "pass",
            "samples": 400, "expected_samples": 400, "passed": 399, "required_passes": 396,
            "notes": ["1 of 400 outputs outside the tolerance but within the outlier gate (at most 4 allowed)"],
            "outliers": [{"sample_id": "136:sentence1", "explanation": "cosine 0.99940, relative L2 0.0346"}]}
    write_report(tmp_path, {"model": "m", "provenance": {}, "accuracy": [item]})
    assert "| tolerated outlier 136:sentence1: cosine 0.99940, relative L2 0.0346 |" in (tmp_path / "report.md").read_text()
    page = report_html._accuracy([item])
    assert "tolerated outlier" in page and "136:sentence1" in page and "relative L2 0.0346" in page


def test_lance_qualification_has_a_native_path_and_sizes_the_multimodal_benchmark():
    from trtmc_aiperf_qual.config import Environment
    from trtmc_aiperf_qual.models import resolve_model

    repository = Path(__file__).resolve().parents[3]
    model = resolve_model("lance-3b-x2t-image", Environment({"repo": str(repository)}))
    assert model["reference"]["backend"] == "reference" and "not_covered" not in model["reference"]
    assert (repository / model["reference"]["adapter"]).is_file()
    assert model["candidate"]["benchmark_sequence_length"]["extra_tokens"] == 288
    assert model["candidate"]["tokenizer_subfolder"] == "Lance_3B"


def test_internlm2_counts_prompts_with_the_bundles_tokenizer_json():
    from trtmc_aiperf_qual.config import Environment
    from trtmc_aiperf_qual.models import resolve_model

    repository = Path(__file__).resolve().parents[3]
    model = resolve_model("internlm2-1.8b", Environment({"repo": str(repository)}))
    assert model["reference"]["trust_remote_code"]
    # The repository families/internlm/tokenizer_json.py builds the bundle's tokenizer from.
    assert model["candidate"]["tokenizer_json"] == {
        "repo": "internlm/internlm2-step-prover", "revision": "9e24972976836edf59be9eb14050437c60f50a6c"}
