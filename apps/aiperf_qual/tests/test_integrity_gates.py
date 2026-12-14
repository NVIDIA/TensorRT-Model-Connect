# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import contextmanager

import numpy as np
import pytest
from PIL import Image

from trtmc_aiperf_qual import absolute, cli, geneval, runner
from trtmc_aiperf_qual.config import Environment


def _parity_side(observations, rejected=None):
    return {"observations": {"greedy": observations}, "exit": {"greedy": 0}, "timings": {"greedy": {}},
            **({"rejected": {"greedy": rejected}} if rejected else {})}


def test_family_parity_capacity_rejection_fails_without_omitting_samples(monkeypatch):
    """Fixed-input family_parity must fail on candidate 422 capacity rejections without shrinking expected_samples."""
    monkeypatch.setattr(absolute.gold_metrics, "_family_checker", lambda entrypoint: lambda c, n, g: (True, "ok"))
    obs = {0: {"ok": True}, 1: {"ok": True}}
    item = {"suite": "fixed-parity", "metric": "family_parity", "gate": {"checker": "families.dummy.parity:check"}}
    problems = [{"sample_id": "case-0"}, {"sample_id": "case-1"}]
    native = _parity_side(obs)
    candidate = _parity_side({0: obs[0]}, rejected={1: "input exceeds bundle engine capacity"})

    entry = absolute.judge_in_capacity(item, problems, candidate, native)

    assert entry["status"] == "fail"
    assert entry["expected_samples"] == 2
    assert entry["passed"] == 1
    assert entry["capacity_rejections"] == 1
    assert "out_of_capacity" not in entry
    assert any("1 of 2 problems exceed" in note for note in entry["notes"])


def _passing_clip_t_entry(candidate_scores, native_scores):
    problems = [{"task": "geneval", "gold": f"prompt {index}"} for index in range(len(native_scores))]
    sides = {
        "candidate": {"observations": {"greedy": {i: {"value": score} for i, score in enumerate(candidate_scores)}},
                      "exit": {"greedy": 0}, "timings": {"greedy": {}}},
        "native": {"observations": {"greedy": {i: {"value": score} for i, score in enumerate(native_scores)}},
                   "exit": {"greedy": 0}, "timings": {"greedy": {}}},
    }
    item = {"suite": "geneval", "metric": "precomputed_mean", "gate": {"margin": 1.0}}
    return absolute.judge(item, problems, sides["candidate"], sides["native"])


@pytest.mark.parametrize("mutant, expected_fragment", [
    ({"size": [64, 64], "mode": "RGB", "channel_std": [40.0, 42.0, 38.0]}, "size [64, 64] != native [512, 512]"),
    ({"size": [512, 512], "mode": "L", "channel_std": [40.0, 40.0, 40.0]}, "mode L != native RGB"),
    ({"size": [512, 512], "mode": "RGB", "channel_std": [0.0, 0.0, 0.0]}, "collapsed image"),
    ({"size": [512, 512], "mode": "RGB", "channel_std": [40.0, 0.0, 38.0]}, "channel collapse"),
    ({"missing": True}, "missing candidate image"),
])
def test_geneval_output_guards_reject_wrong_size_mode_collapsed_and_missing_images(mutant, expected_fragment):
    native = [{"clip_t": 30.0, "size": [512, 512], "mode": "RGB", "channel_std": [40.0, 42.0, 38.0]} for _ in range(4)]
    candidate = [dict(row) for row in native]
    candidate[2] = {"clip_t": 31.0, **mutant}

    base = _passing_clip_t_entry([row["clip_t"] for row in candidate], [row["clip_t"] for row in native])
    assert base["status"] == "pass"

    guarded = geneval.apply_output_guards(base, candidate, native, max_clip_t_drop=geneval.DEFAULT_MAX_CLIP_T_DROP)

    assert guarded["status"] == "fail"
    assert any("output integrity checks" in reason for reason in guarded["reasons"])
    assert any(expected_fragment in failure["explanation"] for failure in guarded["failures"])


def test_geneval_channel_collapse_detected_even_when_another_native_channel_is_flat():
    """A flat native channel [0, 42, 43] must not mask channel 1 collapsing to 0 in candidate [0, 0, 43]."""
    native = [{"clip_t": 30.0, "size": [512, 512], "mode": "RGB", "channel_std": [0.0, 42.0, 43.0]}] * 4
    candidate = [dict(row) for row in native]
    candidate[1] = {"clip_t": 31.0, "size": [512, 512], "mode": "RGB", "channel_std": [0.0, 0.0, 43.0]}

    base = _passing_clip_t_entry([row["clip_t"] for row in candidate], [row["clip_t"] for row in native])
    guarded = geneval.apply_output_guards(base, candidate, native, max_clip_t_drop=geneval.DEFAULT_MAX_CLIP_T_DROP)

    assert guarded["status"] == "fail"
    assert any("channel collapse on channel(s) [1]" in failure["explanation"] for failure in guarded["failures"])


def test_geneval_clip_t_per_prompt_drop_fails_and_survives_rejudge(tmp_path):
    """A catastrophic single-prompt CLIP-T drop must fail even when the mean passes, and rejudge must preserve it."""
    native_scores = [30.0] * 10
    candidate_scores = [32.0] * 9 + [15.0]  # mean is 30.3 > 30.0, but prompt 9 dropped by 15.0 > 10.0
    native = [{"clip_t": s, "size": [512, 512], "mode": "RGB", "channel_std": [35.0, 36.0, 34.0]} for s in native_scores]
    candidate = [{"clip_t": s, "size": [512, 512], "mode": "RGB", "channel_std": [35.0, 36.0, 34.0]}
                 for s in candidate_scores]

    base = _passing_clip_t_entry(candidate_scores, native_scores)
    assert base["status"] == "pass"
    guarded = geneval.apply_output_guards(base, candidate, native, max_clip_t_drop=geneval.DEFAULT_MAX_CLIP_T_DROP)

    assert guarded["status"] == "fail"
    assert guarded["gate"]["max_prompt_drop"] == geneval.DEFAULT_MAX_CLIP_T_DROP
    assert any("CLIP-T drop limit" in reason for reason in guarded["reasons"])
    assert guarded["failures"][0]["sample_id"] == "9"

    report = {"model": "m", "task": "text_to_image", "accuracy": [guarded], "performance": [], "provenance": {}}
    (tmp_path / "report.json").write_text(json.dumps(report))
    (tmp_path / "model.json").write_text(json.dumps({"absolute": [], "supplementary": []}))

    cli.rejudge_reports([tmp_path])
    rejudged = json.loads((tmp_path / "report.json").read_text())["accuracy"][0]
    assert rejudged["status"] == "fail"
    assert any("CLIP-T drop limit" in reason for reason in rejudged["reasons"])


def test_geneval_score_script_inspects_raw_worker_png_before_media_frames(tmp_path):
    """inspect_source must read raw mode from output*.png before media_frames() converts it to RGB."""
    import re

    converted_rgb = np.zeros((64, 96, 3), dtype=np.uint8)
    namespace = {"Path": type(tmp_path), "np": np, "re": re, "Image": Image, "media_frames": lambda directory: [converted_rgb]}
    start = geneval.SCORE.index("def _natural_key(")
    end = geneval.SCORE.index("def first_frame(")
    exec(geneval.SCORE[start:end], namespace)  # noqa: S102 - executing module's own helper in test
    inspect_source = namespace["inspect_source"]

    worker_dir = tmp_path / "worker"
    worker_dir.mkdir()
    gray_worker = worker_dir / "output_0.png"
    gradient_gray = np.tile(np.linspace(0, 255, 96, dtype=np.uint8), (64, 1))
    Image.fromarray(gradient_gray, mode="L").save(gray_worker)

    # Even when files=[] and media_frames() returns RGB, inspect_source reads raw output_0.png mode="L".
    worker_info = inspect_source({"dir": str(worker_dir), "files": []})
    assert worker_info["size"] == [96, 64] and worker_info["mode"] == "L"
    assert worker_info["channel_std"][0] > 50.0

    # Natural numeric ordering for 49 video frames: middle frame is output_24.png (not lexicographic output_30.png).
    video_dir = tmp_path / "video49"
    video_dir.mkdir()
    textured = np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (32, 1))
    textured_rgb = np.stack([textured, textured, textured], axis=-1)
    black_rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    for idx in range(49):
        Image.fromarray(black_rgb if idx == 24 else textured_rgb, mode="RGB").save(video_dir / f"output_{idx}.png")
    vid_info = inspect_source({"dir": str(video_dir), "files": [f"output_{i}.png" for i in range(49)]})
    assert all(std == pytest.approx(0.0) for std in vid_info["channel_std"])


@pytest.mark.parametrize("reference_cfg, extra_native_stats, expected_reason", [
    ({"perf_precision": "fp16", "precision": "fp32"}, {"precision_fallback": "fp16 unsupported"},
     "candidate precision failed"),
    ({"perf_precision": "fp16", "precision": "fp32", "timing_precision": "fp32"}, {}, "TRTMC runs fp16"),
])
def test_order_check_flags_reference_precision_fallback_or_mismatch(tmp_path, monkeypatch, reference_cfg,
                                                                   extra_native_stats, expected_reason):
    @contextmanager
    def nothing(*args, **kwargs):
        yield {"url": "u", "info": {}}

    suite = type("Suite", (), {"name": "catalog", "samples": [{"request": {"prompt": "p"}}]})()
    base = {"p50_ms": 10.0, "ci_percent": 1.0, "runs": 3, "work": [(("tokens", 32),)], "work_missing": 0,
            "gpu_busy_percent": 0.0}
    measurements = iter([{**base, **extra_native_stats}, {**base, "p50_ms": 2.0}, {**base, "p50_ms": 2.0}, base])
    monkeypatch.setattr(runner, "reference_python", lambda environment, model: "python")
    monkeypatch.setattr(runner, "build_suite", lambda definition, environment: "suite")
    monkeypatch.setattr(runner, "serving", nothing)
    monkeypatch.setattr(runner, "gpu_exclusive", nothing)
    monkeypatch.setattr(runner, "probe", lambda *args: None)
    monkeypatch.setattr(runner, "perf_suites", lambda environment, model, perf_suite, service=None: [suite])
    monkeypatch.setattr(runner, "_perf_run", lambda *args: (None, dict(next(measurements))))
    model = {"model": "m", "operation": "generate", "reference": reference_cfg,
             "performance": {"suite": {}, "max_ci_percent": 5.0, "aggregation": {"eager": "mean"},
                             "guard_percent": 4, "measurement": {"warmup": 0, "requests": 1, "runs": 3}}}

    result = runner.order_check(Environment({}), model, tmp_path)

    assert result["status"] == "unresolved"
    assert any(expected_reason in problem for problem in result["problems"])


def test_rejudge_recovers_legacy_smoke_verdict_from_original_report(tmp_path):
    """A previously rejudged legacy smoke report without mode recovers smoke-pass from report.original.json."""
    from types import SimpleNamespace

    from trtmc_aiperf_qual import execution, judge

    def rec(ms):
        return {"metadata": {"session_num": 0, "conversation_id": "session_000000", "benchmark_phase": "profiling"},
                "status": 200, "payload": {"prompt": "0"}, "responses": [{"text": json.dumps({
                    "trtmc_timing": {"model_call_ms": ms},
                    "trtmc_observation": {"output_tokens": 1, "text": "C"}})}]}

    evidence = execution.Session(
        tmp_path, {}, lambda: 0,
        lambda obs: judge.work_signature("generate", obs),
        lambda c, n: judge.work_check({"work": [c] if c is not None else []},
                                      {"work": [n] if n is not None else []}) is None,
    )
    for side, ms in (("candidate", 20), ("reference", 40)):
        directory = tmp_path / side
        directory.mkdir(parents=True)
        rows = [rec(ms)]
        (directory / "profile_export_raw.jsonl").write_text(json.dumps(rows[0]) + "\n")
        evidence.record(SimpleNamespace(directory=directory, exit_code=0, raw_records=lambda rows=rows: rows), {
            "name": "mmlu-0shot", "role": "both", "warmup": 1, "gpu_busy_percent": 0, "expected_requests": 1,
            "identity": {"side": side, "operation": "generate", "precision": "fp16", "concurrency": 1,
                         "timing_scope": "task-call-wall"},
        })
    quality = [{"suite": "mmlu-0shot", "source": "absolute", "status": "pass", "samples": 1, "expected_samples": 1}]
    base = {"model": "demo", "performance_source": "quality", "accuracy": quality,
            "performance": evidence.natural_performance(quality), "provenance": {},
            "execution": {"records": str(tmp_path / "execution.jsonl")}}
    original = {**base, "verdict": {"acc": "pass", "perf": "measured", "lights": {}, "category": "smoke-pass", "failing": []}}
    report = {**base, "verdict": {"acc": "pass", "perf": "measured", "lights": {}, "category": "pass", "failing": []}}
    (tmp_path / cli.ORIGINAL_REPORT).write_text(json.dumps(original))
    (tmp_path / "report.json").write_text(json.dumps(report))
    (tmp_path / "model.json").write_text(json.dumps({"absolute": [{"suite": "mmlu-0shot"}], "supplementary": []}))

    cli.rejudge_reports([tmp_path])
    updated = json.loads((tmp_path / "report.json").read_text())
    assert updated["verdict"]["category"] == "smoke-pass"

    # A truncated/corrupt report.original.json must not abort rejudge when report.json is valid.
    (tmp_path / cli.ORIGINAL_REPORT).write_text("{truncated")
    (tmp_path / "report.json").write_text(json.dumps({**original, "mode": "smoke"}))
    cli.rejudge_reports([tmp_path])
    assert json.loads((tmp_path / "report.json").read_text())["verdict"]["category"] == "smoke-pass"
