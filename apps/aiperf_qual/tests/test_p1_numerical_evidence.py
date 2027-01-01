# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and regression tests for P1 numerical failure boundary evidence, precision split, and retention."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trtmc_aiperf_qual import (
    absolute,
    campaign,
    diagnostics,
    geneval,
    gold_metrics,
    intelligibility,
    models,
    replay_parity,
    report,
    retention,
    runner,
)
from trtmc_aiperf_qual.config import ConfigError, Environment


def test_paired_separates_missing_output_from_parse_error_and_captures_full_ledger() -> None:
    problems = [
        {"sample_id": f"mmlu/{i}", "task": "mmlu", "gold": "A", "request": {"prompt": f"Q{i}", "seed": 7}}
        for i in range(15)
    ]
    cand_records: dict[int, dict] = {}
    nat_records: dict[int, dict] = {}
    cand_tokens: dict[int, list[int]] = {}
    nat_tokens: dict[int, list[int]] = {}

    for i in range(15):
        nat_records[i] = {"passed": True, "unparsed": False, "actual": "A", "model_output": "Answer: A"}
        nat_tokens[i] = [10, 20, 30, 40]
        if i < 3:
            # Passing controls
            cand_records[i] = {"passed": True, "unparsed": False, "actual": "A", "model_output": "Answer: A"}
            cand_tokens[i] = [10, 20, 30, 40]
        elif i < 6:
            # Missing outputs (not present in candidate records before _missing_as_wrong)
            continue
        elif i < 10:
            # Unparsed non-empty malformed outputs
            cand_records[i] = {"passed": False, "unparsed": True, "actual": "PARSE_ERROR", "model_output": "Maybe Z"}
            cand_tokens[i] = [10, 20, 99, 100]
        else:
            # Parsed wrong outputs (tolerance_exceeded)
            cand_records[i] = {"passed": False, "unparsed": False, "actual": "B", "model_output": "Answer: B"}
            cand_tokens[i] = [10, 20, 30, 41]

    candidate = {"records": {"greedy": cand_records}, "token_ids": {"greedy": cand_tokens}, "exit": 0}
    native = {"records": {"greedy": nat_records}, "token_ids": {"greedy": nat_tokens}, "exit": 0}
    item = {
        "suite": "mmlu-suite",
        "plugin": "mmlu",
        "gate": {"margin_points": 2.0, "alpha": 0.05},
    }

    with diagnostics.session() as collector:
        entry = absolute.judge(item, problems, candidate, native)

    # report.json keeps its compact 5-example summary, while distinguishing missing vs unparsed counts.
    assert len(entry["failures"]) == 5
    assert entry["counts"]["trtmc_missing"] == 3
    assert entry["counts"]["trtmc_unparsed"] == 4

    suite_diag = collector.suites["mmlu-suite"]
    assert suite_diag["total_failures"] == 12
    assert len(suite_diag["failures"]) == 12
    assert suite_diag["truncated_failures"] == 0
    assert suite_diag["failure_kind_counts"] == {
        "missing_output": 3,
        "parse_error": 4,
        "tolerance_exceeded": 5,
    }
    assert len(suite_diag["passing_controls"]) == diagnostics.MAX_PASSING_CONTROLS
    by_idx = {row["index"]: row for row in suite_diag["failures"]}
    assert by_idx[3]["failure_kind"] == "missing_output"
    assert by_idx[6]["failure_kind"] == "parse_error"
    assert by_idx[6]["diff"]["token_divergence"]["step"] == 2
    assert by_idx[6]["diff"]["token_divergence"]["candidate_token_id"] == 99
    assert by_idx[6]["diff"]["token_divergence"]["native_token_id"] == 30
    assert by_idx[10]["failure_kind"] == "tolerance_exceeded"
    assert by_idx[10]["diff"]["token_divergence"]["step"] == 3
    assert by_idx[10]["diff"]["text_divergence"]["char_offset"] == 8


def test_parity_self_check_distinguishes_missing_invalid_parse_and_tolerance() -> None:
    problems = [{"sample_id": f"s{i}", "request": {"prompt": f"p{i}"}} for i in range(6)]
    theirs = {i: {"values": [1.0, 2.0, 3.0]} for i in range(6)}
    mine = {
        0: {"values": [1.0, 2.0, 3.0]},  # passing control
        1: {"values": [1.0, 2.0, 3.0]},  # passing control
        # 2 missing -> missing_output
        3: {"values": [float("nan"), 2.0, 3.0]},  # non-finite -> invalid_numeric
        4: {"bad_field": "oops"},  # malformed -> parse_error
        5: {"values": [5.0, 2.0, 3.0]},  # numeric mismatch -> tolerance_exceeded
    }

    def compare(c: dict, n: dict, gate: dict) -> tuple[bool | None, str]:
        if "values" not in c or "values" not in n:
            return None, "missing values field"
        cvals, nvals = c["values"], n["values"]
        if any(x != x for x in cvals) or any(x != x for x in nvals):
            return False, "non-finite values in output"
        max_diff = max(abs(a - b) for a, b in zip(cvals, nvals))
        if max_diff > gate["max_abs_diff"]:
            return False, f"max_abs_diff {max_diff:.3f} > {gate['max_abs_diff']}"
        return True, f"max_abs_diff {max_diff:.3f}"

    item = {
        "suite": "parity-suite",
        "metric": "vector_parity",
        "gate": {
            "max_abs_diff": 0.1,
            # Even with generous outlier policy, missing/invalid/parse failures must NEVER be tolerated.
            "outliers": {"max_fraction": 0.9, "gate": {"max_abs_diff": 100.0}},
        },
    }

    orig_compare = gold_metrics.PARITY.get("vector_parity")
    gold_metrics.PARITY["vector_parity"] = compare
    try:
        with diagnostics.session() as collector:
            entry = absolute.judge_parity(
                item,
                problems,
                {"observations": {"greedy": mine}, "exit": 0},
                {"observations": {"greedy": theirs}, "exit": 0},
            )
    finally:
        if orig_compare is None:
            gold_metrics.PARITY.pop("vector_parity", None)
        else:
            gold_metrics.PARITY["vector_parity"] = orig_compare

    assert entry["status"] == "fail"
    suite_diag = collector.suites["parity-suite"]
    assert suite_diag["failure_kind_counts"] == {
        "invalid_numeric": 1,
        "missing_output": 1,
        "parse_error": 1,
        "tolerance_exceeded": 1,
    }
    by_idx = {row["index"]: row for row in suite_diag["failures"]}
    assert by_idx[2]["failure_kind"] == "missing_output"
    assert by_idx[3]["failure_kind"] == "invalid_numeric"
    assert by_idx[3]["explanation"] != absolute.NO_ANSWER
    assert by_idx[4]["failure_kind"] == "parse_error"
    assert by_idx[4]["explanation"] != absolute.NO_ANSWER
    assert by_idx[5]["failure_kind"] == "tolerance_exceeded"
    assert by_idx[5]["diff"]["values"]["max_abs_diff"] == pytest.approx(4.0)
    assert len(suite_diag["passing_controls"]) == 2


def test_capacity_diagnostics_tracks_rejected_samples_for_filtered_and_strict_suites() -> None:
    problems = [{"sample_id": f"t/{i}", "task": "t", "gold": "yes"} for i in range(4)]
    native = {
        "records": {"greedy": {i: {"passed": True, "actual": "yes"} for i in range(4)}},
        "exit": 0,
    }
    # Index 1 rejected for exceeding capacity; index 2 fails accuracy.
    candidate = {
        "records": {
            "greedy": {
                0: {"passed": True, "actual": "yes"},
                2: {"passed": False, "actual": "no"},
                3: {"passed": True, "actual": "yes"},
            }
        },
        "rejected": {"greedy": {1: "HTTP 422: sequence length 8192 exceeds capacity 4096"}},
        "exit": 0,
    }
    item = {
        "suite": "cap-suite",
        "plugin": "t",
        "gate": {"margin_points": 0.5, "alpha": 0.05},
    }
    with diagnostics.session() as collector:
        entry = absolute.judge_in_capacity(item, problems, candidate, native)

    assert entry["out_of_capacity"] == 1
    suite_diag = collector.suites["cap-suite"]
    assert suite_diag["total_failures"] == 2
    assert suite_diag["truncated_failures"] == 0
    assert suite_diag["failure_kind_counts"] == {"capacity_rejected": 1, "tolerance_exceeded": 1}
    assert sum(suite_diag["failure_kind_counts"].values()) == suite_diag["total_failures"]
    assert suite_diag["failures"][0]["index"] == 2
    assert suite_diag["failures"][0]["sample_id"] == "t/2"
    assert suite_diag["capacity_rejections_detail"] == [
        {
            "index": 1,
            "failure_kind": "capacity_rejected",
            "reason": "HTTP 422: sequence length 8192 exceeds capacity 4096",
        }
    ]


def test_utterance_ledger_and_tts_validity_diagnostics_allow_exact_cpu_wer_recomputation() -> None:
    problems = [
        {"sample_id": "utt-0", "gold": "hello world today", "request": {"seed": 11}},
        {"sample_id": "utt-1", "gold": "the quick brown fox", "request": {"seed": 12}},
        {"sample_id": "utt-2", "gold": "good morning", "request": {"seed": 13}},
    ]
    cand_obs = {
        0: {"text": "hello world today"},
        1: {"text": "the slow brown cat"},  # 2 word errors / 4 ref words
        # 2 missing -> 2 word errors / 2 ref words
    }
    nat_obs = {
        0: {"text": "hello world today"},
        1: {"text": "the quick brown fox"},
        2: {"text": "good morning"},
    }
    ledger = diagnostics.build_utterance_ledger(problems, cand_obs, nat_obs, metric="wer")
    assert ledger["total_utterances"] == 3
    assert ledger["total_ref_units"] == 9
    assert ledger["candidate_total_errors"] == 4
    assert ledger["native_total_errors"] == 0
    assert ledger["candidate_corpus_rate"] == pytest.approx(100.0 * 4 / 9, abs=1e-3)
    assert sum(u["candidate_errors"] for u in ledger["utterances"]) == ledger["candidate_total_errors"]
    assert sum(u["ref_units"] for u in ledger["utterances"]) == ledger["total_ref_units"]
    assert ledger["top_regressing_utterances"][0]["sample_id"] in {"utt-1", "utt-2"}

    # TTS validity diagnostics classify missing/non-finite/silent audio cleanly.
    with diagnostics.session() as collector:
        val_entry = intelligibility.validity(
            problems,
            [
                {"finite": True, "dbfs": -18.0, "seconds": 1.5, "text": "hello world today"},
                {"finite": False, "dbfs": -15.0, "seconds": 1.2, "text": ""},
                None,
            ],
            [
                {"finite": True, "dbfs": -18.0, "seconds": 1.5, "text": "hello world today"},
                {"finite": True, "dbfs": -16.0, "seconds": 1.2, "text": "the quick brown fox"},
                {"finite": True, "dbfs": -17.0, "seconds": 1.0, "text": "good morning"},
            ],
        )
    assert val_entry["status"] == "fail"
    tts_diag = collector.suites["tts-validity"]
    assert tts_diag["failure_kind_counts"] == {"invalid_numeric": 1, "missing_output": 1}
    assert len(tts_diag["passing_controls"]) == 1


def test_diagnostics_session_write_bounds_large_ledgers_and_preserves_runtime_identity(tmp_path: Path) -> None:
    many_failures = [
        {"index": i, "sample_id": f"s/{i}", "failure_kind": "tolerance_exceeded", "explanation": f"err {i}"}
        for i in range(diagnostics.MAX_LEDGER_FAILURES + 25)
    ]
    collector = diagnostics.Session()
    collector.record_service("candidate", {"backend": "trtmc", "precision": "fp8", "mode": "eager"})
    collector.record_service(
        "reference",
        {
            "backend": "reference",
            "precision": "fp32",
            "mode": "eager",
            "numerics": {"tf32": False, "matmul_allow_tf32": False, "cudnn_allow_tf32": False},
            "tokenizer": {"class": "SqueezeBertTokenizer", "do_lower_case": False, "is_fast": False},
        },
    )
    collector.record_suite(
        diagnostics.build_suite_record(
            suite="big-suite",
            source="absolute",
            benchmark="exact",
            metric="exact",
            status="fail",
            expected_samples=300,
            samples=300,
            failures=many_failures,
        )
    )
    result = {
        "model": "demo-fp8",
        "family": "demo",
        "operation": "text_generation",
        "task": "TextGeneration",
        "accuracy_source": "gold",
        "verdict": {"category": "acc-issue", "acc": "fail"},
        "reference": {
            "backend": "reference",
            "precision": "fp32",
            "timing_precision": "bf16",
            "accuracy_precision": "fp32",
            "actual_perf_precision": "bf16",
            "actual_accuracy_precision": "fp32",
            "accuracy_precision_source": "declared",
        },
        "accuracy": [{"suite": "big-suite", "status": "fail", "reasons": ["too many errors"]}],
    }
    written = diagnostics.write_diagnostics(
        tmp_path,
        result,
        model={"candidate": {"precision": "fp8", "checkpoint": "org/demo", "revision": "abc123"}},
        collector=collector,
    )
    assert written == tmp_path / diagnostics.FILENAME
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["schema_version"] == diagnostics.SCHEMA_VERSION
    assert payload["summary"]["total_failures"] == diagnostics.MAX_LEDGER_FAILURES + 25
    assert payload["summary"]["failure_kind_counts"] == {"tolerance_exceeded": diagnostics.MAX_LEDGER_FAILURES + 25}
    assert len(payload["suites"][0]["failures"]) == diagnostics.MAX_LEDGER_FAILURES
    assert payload["suites"][0]["truncated_failures"] == 25
    assert payload["runtime_identity"]["reference"]["accuracy_precision"] == "fp32"
    assert payload["runtime_identity"]["reference"]["timing_precision"] == "bf16"
    assert payload["runtime_identity"]["reference"]["services"][0]["tokenizer"]["do_lower_case"] is False
    assert payload["runtime_identity"]["reference"]["services"][0]["numerics"]["tf32"] is False


def test_geneval_output_guards_preserve_existing_suite_controls_and_failures() -> None:
    with diagnostics.session() as collector:
        collector.record_suite(
            diagnostics.build_suite_record(
                suite="geneval-t2i",
                source="task",
                benchmark="geneval",
                metric="geneval",
                status="pass",
                expected_samples=2,
                samples=2,
                failures=[],
                passing_controls=[{"index": 0, "sample_id": "0"}],
            )
        )
        entry = {
            "suite": "geneval-t2i",
            "source": "task",
            "benchmark": "geneval",
            "status": "pass",
            "samples": 2,
            "expected_samples": 2,
            "metrics": {"native_score": 0.75, "test": {"outcome": "pass", "regression_points": 0.0}},
            "gate": {"margin_points": 5.0},
        }
        updated = geneval.apply_output_guards(
            entry,
            candidate=[
                {"finite": True, "std": 10.0, "clip_t": 0.30},
                {"finite": False, "std": 0.0, "clip_t": 0.05},
            ],
            native=[
                {"finite": True, "std": 10.0, "clip_t": 0.31},
                {"finite": True, "std": 12.0, "clip_t": 0.32},
            ],
            max_clip_t_drop=0.1,
        )
    assert updated["status"] == "fail"
    suite_diag = collector.suites["geneval-t2i"]
    assert len(suite_diag["passing_controls"]) == 1
    assert suite_diag["total_failures"] >= 1


def test_replay_parity_records_full_untruncated_failures() -> None:
    suite = SimpleNamespace(
        name="t2i-replay",
        samples=[{"sample_id": f"img-{i}"} for i in range(14)],
    )
    verdict = {
        "status": "fail",
        "samples": 14,
        "passed": 2,
        "gate": {"min_psnr_db": 25.0},
        "metrics": {"per_sample": [{"sample_id": f"img-{i}", "psnr": 20.0} for i in range(14)]},
        "failures": [{"sample_id": f"img-{i}", "explanation": f"PSNR 18.{i} below 25"} for i in range(12)],
    }
    outputs = {
        "candidate": [(Path(f"/tmp/cand-{i}.png"), {}) for i in range(14)],
        "native": [(Path(f"/tmp/nat-{i}.png"), {}) for i in range(14)],
    }
    with diagnostics.session() as collector:
        entry = replay_parity.item(suite, verdict, "bf16", "fp32", outputs)

    assert len(entry["failures"]) == 10
    suite_diag = collector.suites["replay-parity"]
    assert suite_diag["total_failures"] == 12
    assert len(suite_diag["failures"]) == 12


def test_accuracy_precision_decoupled_from_timing_precision_and_reported(tmp_path: Path) -> None:
    ref = {
        "backend": "reference",
        "precision": "fp32",
        "perf_precision": "fp16",
        "timing_precision": "bf16",
        "accuracy_precision": "fp32",
    }
    assert runner.timing_precisions(ref) == ["bf16"]
    assert runner.accuracy_precisions(ref) == ["fp32"]

    reported = runner.reported_reference(
        ref,
        performance=[{"reference": {"precision": "bf16"}}],
        accuracy=[{"native": {"precision": "fp32"}}],
    )
    assert reported["timing_precision"] == "bf16"
    assert reported["accuracy_precision"] == "fp32"
    assert reported["actual_perf_precision"] == "bf16"
    assert reported["actual_accuracy_precision"] == "fp32"
    assert reported["accuracy_precision_source"] == "declared"

    # Backward compatibility: without accuracy_precision, falls back to timing_precisions and labels the source.
    legacy_ref = {
        "backend": "reference",
        "precision": "fp32",
        "perf_precision": "fp16",
        "timing_precision": "bf16",
    }
    assert runner.accuracy_precisions(legacy_ref) == ["bf16"]
    legacy_reported = runner.reported_reference(legacy_ref, [], [])
    assert legacy_reported["accuracy_precision_source"] == "timing_precision_fallback"

    # report.md explicitly displays accuracy precision when it differs from perf precision.
    report.write_report(
        tmp_path,
        {
            "model": "demo-fp16",
            "task": "ImageClassification",
            "operation": "image_classification",
            "verdict": {"category": "acc-issue", "acc": "fail", "perf": "measured"},
            "reference": reported,
            "provenance": {"aiperf": "0.13.0", "plugins": "0.1.0"},
            "accuracy": [],
            "performance": [],
        },
    )
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "accuracy precision fp32" in md


def test_models_rejects_invalid_accuracy_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = Path(__file__).resolve().parents[3]
    profile = models.catalog_profiles(repo)[0].name
    monkeypatch.setattr(models, "profile_override", lambda prof, root: {"reference": {"accuracy_precision": "int4"}})
    with pytest.raises(ConfigError, match="reference.accuracy_precision"):
        models.resolve_model(profile, Environment({"repo": str(repo)}))


def test_retention_acc_issue_policies_backward_compatible_and_bounded(tmp_path: Path) -> None:
    assert diagnostics.FILENAME in campaign.RESULT_FILES

    # Legacy policies MUST keep deleting acc-issue bundles (backward compatibility).
    assert retention.should_delete_bundle("delete_unless_error", "acc-issue", built=True) is True
    assert retention.should_delete_bundle("delete_built_unless_error", "acc-issue", built=True) is True
    assert retention.should_delete_bundle("delete_built_unless_error", "acc-issue", built=False) is False

    # New failure-retaining policies keep acc-issue (plus errors) while still deleting passing bundles.
    assert retention.should_delete_bundle("delete_unless_failure", "acc-issue", built=True) is False
    assert retention.should_delete_bundle("delete_unless_failure", "acc-issue", built=False) is False
    assert retention.should_delete_bundle("delete_unless_failure", "pass", built=True) is True
    assert retention.should_delete_bundle("delete_unless_failure", "measured", built=True) is True
    assert retention.should_delete_bundle("delete_built_unless_failure", "acc-issue", built=True) is False
    assert retention.should_delete_bundle("delete_built_unless_failure", "pass", built=True) is True
    assert retention.should_delete_bundle("delete_built_unless_failure", "pass", built=False) is False

    env = Environment({"retention": {"bundle": "delete_built_unless_failure", "temporary_files": "delete_unless_failure"}})
    assert retention.policies(env) == ("delete_built_unless_failure", "retain")

    # Bounded TTL/budget pruning evicts heavy plan files from retained acc-issue bundles while keeping runtime.json.
    bundle_root = tmp_path / "bundles"
    bdir = bundle_root / "red-model"
    bdir.mkdir(parents=True)
    plan_file = bdir / "model.plan"
    plan_file.write_bytes(b"X" * 4096)
    runtime_json = bdir / "runtime.json"
    runtime_json.write_text('{"precision": "fp16"}\n', encoding="utf-8")

    retention.record_failed_bundle(
        bundle_root,
        "red-model",
        profile="red-model",
        now=100.0,
        built=True,
        category="acc-issue",
    )
    entries = retention._read_failure_ledger(bundle_root, retention.FAILED_BUNDLES_LEDGER)
    assert entries["red-model"]["category"] == "acc-issue"

    # Within TTL and budget -> preserved.
    keep_res = retention.prune_failed_bundles(
        bundle_root,
        ["red-model"],
        budget_bytes=1024 * 1024,
        ttl_seconds=3600.0,
        now=200.0,
        built_only=True,
    )
    assert keep_res["evicted"] == []
    assert plan_file.is_file()
    assert runtime_json.is_file()

    # Past TTL -> heavy plan evicted, small runtime.json diagnostic preserved.
    evict_res = retention.prune_failed_bundles(
        bundle_root,
        ["red-model"],
        budget_bytes=1024 * 1024,
        ttl_seconds=60.0,
        now=200.0,
        built_only=True,
    )
    assert evict_res["reclaimed_bytes"] >= 4096
    assert not plan_file.exists()
    assert runtime_json.is_file()


def test_diagnostics_overflow_safe_and_isolated_from_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    # Extreme finite floats (1e200, 1e308, 1e-300) and huge ints must NEVER raise OverflowError.
    diff_200 = diagnostics.summarize_pair_diff(
        {"values": [1e200, 2e200]},
        {"values": [1e200, 2.001e200]},
    )
    assert diff_200 is not None
    assert diff_200["values"]["cosine"] == pytest.approx(1.0, abs=1e-4)
    assert diff_200["values"]["relative_l2"] is not None

    diff_308 = diagnostics.summarize_pair_diff(
        {"values": [1e308, -1e308]},
        {"values": [-1e308, 1e308]},
    )
    assert diff_308 is not None
    assert diff_308["values"]["diff_overflow"] is True
    assert diff_308["values"]["cosine"] == pytest.approx(-1.0, abs=1e-6)

    diff_tiny = diagnostics.summarize_pair_diff(
        {"values": [1e-300, 2e-300]},
        {"values": [1e-300, 2e-300]},
    )
    assert diff_tiny is not None
    assert diff_tiny["values"]["cosine"] == pytest.approx(1.0, abs=1e-6)
    assert diff_tiny["values"]["relative_l2"] == pytest.approx(0.0, abs=1e-12)

    assert diagnostics._safe_float(10**400) is None
    assert diagnostics.classify_token_divergence([1, 2], [1, "bad"]) is None

    # A failing diagnostic helper must NEVER break absolute.judge's formal verdict.
    monkeypatch.setattr(diagnostics, "summarize_input", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    problems = [{"task": "t", "gold": "A"}, {"task": "t", "gold": "B"}]
    cand = {"records": {"greedy": {0: {"passed": False, "actual": "X"}, 1: {"passed": True, "actual": "B"}}},
            "exit": {"greedy": 0}, "timings": {"greedy": {}}}
    nat = {"records": {"greedy": {0: {"passed": True, "actual": "A"}, 1: {"passed": True, "actual": "B"}}},
           "exit": {"greedy": 0}, "timings": {"greedy": {}}}
    with diagnostics.session() as collector:
        entry = absolute.judge({"suite": "isolated", "plugin": "p", "gate": {"margin": 1.0}}, problems, cand, nat)
    assert entry["status"] == "fail"
    assert collector.diagnostic_errors
    assert collector.suites["isolated"]["total_failures"] == 1


def test_diagnostics_size_budget_and_string_bounds(tmp_path: Path) -> None:
    huge = "Z" * 100_000
    safe_str = diagnostics._json_safe({"blob": huge})
    assert len(safe_str["blob"]) <= diagnostics.MAX_STRING_CHARS + 32

    collector = diagnostics.Session()
    for s in range(6):
        collector.record_suite(
            diagnostics.build_suite_record(
                suite=f"suite-{s}",
                source="absolute",
                benchmark="bench",
                metric="bench",
                status="fail",
                expected_samples=250,
                samples=250,
                failures=[
                    {
                        "index": i,
                        "sample_id": f"s{s}-{i}",
                        "failure_kind": "tolerance_exceeded",
                        "explanation": "E" * 500,
                        "input_boundary": {"prompt_preview": "P" * 500},
                        "candidate_boundary": {"text_preview": "C" * 500},
                        "native_boundary": {"text_preview": "N" * 500},
                    }
                    for i in range(250)
                ],
            )
        )
    result = {
        "model": "m",
        "family": "f",
        "operation": "op",
        "task": "t",
        "verdict": {"category": "acc-issue"},
        "accuracy": [{"suite": f"suite-{s}", "status": "fail"} for s in range(6)],
    }
    path = diagnostics.write_diagnostics(tmp_path, result, collector=collector, max_bytes=32_000)
    raw = path.read_bytes()
    assert len(raw) <= 32_000
    doc = json.loads(raw.decode("utf-8"))
    assert doc["size_budget"]["truncated"] is True
    assert doc["summary"]["total_failures"] == 6 * 250
    for suite in doc["suites"]:
        assert suite["total_failures"] == 250
        assert suite["failure_kind_counts"] == {"tolerance_exceeded": 250}
        assert suite["truncated_failures"] == 250 - len(suite["failures"])


def test_utterance_ledger_counts_failures_past_300_and_geneval_preserves_totals() -> None:
    problems = [{"sample_id": f"utt-{i}", "gold": "one two three four"} for i in range(350)]
    nat = {i: {"text": "one two three four"} for i in range(350)}
    # Make indices 310..349 regress (349 worst with 6 word edits) and index 340 missing -> ALL past MAX_UTTERANCES (300)!
    cand = {
        i: {
            "text": (
                "one two three four"
                if i < 310
                else ("wrong" if i < 349 else "bad extra words inserted here now")
            )
        }
        for i in range(350)
        if i != 340
    }
    ledger, acc, controls = diagnostics.build_utterance_ledger_with_failures(
        problems, cand, nat, metric="wer", missed_indices={340}
    )
    assert ledger["total_utterances"] == 350
    assert len(ledger["utterances"]) == diagnostics.MAX_UTTERANCES
    assert ledger["truncated_utterances"] == 50
    assert acc.total == 40
    assert acc.kind_counts["missing_output"] == 1
    assert acc.kind_counts["tolerance_exceeded"] == 39
    assert ledger["top_regressing_utterances"][0]["index"] == 349
    assert len(controls) == diagnostics.MAX_PASSING_CONTROLS

    # GenEval output guards must preserve prior truncated total_failures and extra metadata.
    with diagnostics.session() as collector:
        collector.record_suite(
            diagnostics.build_suite_record(
                suite="geneval-trunc",
                source="task",
                benchmark="geneval",
                metric="geneval",
                status="fail",
                expected_samples=260,
                samples=260,
                failures=[{"index": i, "sample_id": str(i), "failure_kind": "tolerance_exceeded"} for i in range(250)],
                passing_controls=[{"index": 255, "sample_id": "255"}],
                extra={"repetitions": ["greedy"], "endpoint": "image_generation"},
            )
        )
        entry = {
            "suite": "geneval-trunc",
            "source": "task",
            "benchmark": "geneval",
            "status": "pass",
            "samples": 260,
            "expected_samples": 260,
            "metrics": {"native_score": 0.8, "test": {"outcome": "pass", "regression_points": 0.0}},
            "gate": {"margin_points": 5.0},
        }
        geneval.apply_output_guards(
            entry,
            candidate=[{"missing": True, "clip_t": 0.0}],
            native=[{"missing": False, "clip_t": 0.3}],
            max_clip_t_drop=0.1,
        )
    srec = collector.suites["geneval-trunc"]
    assert srec["total_failures"] == 251
    assert srec["failure_kind_counts"]["tolerance_exceeded"] == 250
    assert srec["failure_kind_counts"]["missing_output"] == 1
    assert srec["truncated_failures"] == 251 - diagnostics.MAX_LEDGER_FAILURES
    assert srec["repetitions"] == ["greedy"]
    assert len(srec["passing_controls"]) == 1


def test_capacity_diagnostics_strict_past_truncation_and_keep_remaps_utterance_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Strict parity with >200 failures where capacity rejection is at index 210 (past 200 detail cap).
    from trtmc_aiperf_qual import gold_metrics

    def _vec_check(c: dict, n: dict, gate: dict) -> tuple[bool, str]:
        diff = abs(float(c["values"][0]) - float(n["values"][0]))
        return diff <= float(gate["max_abs_diff"]), f"abs diff {diff:.2f}"

    monkeypatch.setitem(gold_metrics.PARITY, "family_parity", _vec_check)
    problems = [{"sample_id": f"p-{i}"} for i in range(215)]
    cand = {
        "observations": {"greedy": {i: {"values": [99.0]} for i in range(210)}},
        "rejected": {"greedy": {i: "exceeds max_seq" for i in range(210, 215)}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    nat = {
        "observations": {"greedy": {i: {"values": [0.0]} for i in range(215)}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    with diagnostics.session() as collector:
        entry = absolute.judge_in_capacity(
            {"suite": "strict-cap", "metric": "family_parity", "gate": {"max_abs_diff": 0.1}},
            problems,
            cand,
            nat,
        )
    assert entry["capacity_rejections"] == 5
    srec = collector.suites["strict-cap"]
    assert srec["total_failures"] == 215
    assert srec["truncated_failures"] == 10
    assert srec["failure_kind_counts"]["capacity_rejected"] == 5
    assert srec["failure_kind_counts"]["tolerance_exceeded"] == 210
    assert srec["failure_kind_counts"].get("missing_output", 0) == 0

    # 2. Non-strict WER suite with index 0 rejected: keep=[1, 2], utterance_ledger + passing_controls must remap!
    wer_problems = [
        {"sample_id": "u0", "gold": "alpha beta"},
        {"sample_id": "u1", "gold": "gamma delta"},
        {"sample_id": "u2", "gold": "epsilon zeta"},
    ]
    wer_cand = {
        "observations": {"greedy": {1: {"text": "wrong wrong"}, 2: {"text": "epsilon zeta"}}},
        "rejected": {"greedy": {0: "audio too long"}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    wer_nat = {
        "observations": {"greedy": {0: {"text": "alpha beta"}, 1: {"text": "gamma delta"}, 2: {"text": "epsilon zeta"}}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    with diagnostics.session() as collector:
        absolute.judge_in_capacity(
            {"suite": "wer-cap", "metric": "wer", "gate": {"margin": 1.0}},
            wer_problems,
            wer_cand,
            wer_nat,
        )
    wrec = collector.suites["wer-cap"]
    assert [u["index"] for u in wrec["utterance_ledger"]["utterances"]] == [1, 2]
    assert [u["index"] for u in wrec["utterance_ledger"]["top_regressing_utterances"]] == [1]
    assert wrec["passing_controls"][0]["index"] == 2
    assert wrec["passing_controls"][0]["input_boundary"]["index"] == 2


def test_token_divergence_past_256_normalizer_hash_and_rejudge_refresh(tmp_path: Path) -> None:
    # 1. Token divergence past step 256 must be detected (not truncated at 256!).
    cand_toks = list(range(300)) + [999]
    nat_toks = list(range(300)) + [111]
    raw_records = [
        {"metadata": {"session_num": 0}, "responses": [{"text": json.dumps({"trtmc_observation": {"token_ids": cand_toks}})}]}
    ]
    loaded = absolute._response_token_ids(raw_records)
    assert len(loaded[0]) == 301
    div = diagnostics.classify_token_divergence(loaded[0], nat_toks)
    assert div is not None and div["identical"] is False and div["step"] == 300

    # 2. Normalizer config_sha256 distinguishes differences beyond 300 chars.
    from trtmc_perf_serving.backends.reference import _describe_tokenizer

    class _FakeNorm:
        def __init__(self, suffix: str) -> None:
            self._s = ("A" * 350) + suffix

        def __getstate__(self) -> bytes:
            return self._s.encode("utf-8")

    class _FakeTok:
        def __init__(self, suffix: str) -> None:
            self.backend_tokenizer = SimpleNamespace(normalizer=_FakeNorm(suffix))

    t1 = _describe_tokenizer(_FakeTok("ONE"))
    t2 = _describe_tokenizer(_FakeTok("TWO"))
    assert t1["normalizer"]["config"] == t2["normalizer"]["config"]
    assert t1["normalizer"]["config_sha256"] != t2["normalizer"]["config_sha256"]
    assert t1["normalizer"]["config_len"] == 353

    # 3. refresh_diagnostics preserves original and syncs verdict + suite status after rejudge.
    orig_doc = {
        "schema_version": diagnostics.SCHEMA_VERSION,
        "model": "m",
        "verdict": {"category": "acc-issue"},
        "runtime_identity": {
            "platform": {},
            "candidate": {"precision": "fp16", "services": [{"backend": "trtmc"}]},
            "reference": {"precision": "fp32", "services": [{"backend": "reference"}]},
        },
        "summary": {"total_suites": 1, "failing_suites": 1, "error_suites": 0, "total_failures": 2, "failure_kind_counts": {"tolerance_exceeded": 2}},
        "suites": [{
            "suite": "mmlu",
            "source": "absolute",
            "status": "fail",
            "total_failures": 2,
            "truncated_failures": 0,
            "failure_kind_counts": {"tolerance_exceeded": 2},
            "failures": [{"index": 0, "sample_id": "mmlu/0", "failure_kind": "tolerance_exceeded"}],
            "passing_controls": [{"index": 1, "sample_id": "mmlu/1"}],
        }],
    }
    (tmp_path / diagnostics.FILENAME).write_text(json.dumps(orig_doc), encoding="utf-8")
    rejudged_result = {
        "model": "m",
        "verdict": {"category": "pass", "acc": "pass", "perf": "measured"},
        "rejudged": {"time": 123.0, "original": "report.original.json"},
        "accuracy": [{"suite": "mmlu", "source": "absolute", "status": "pass", "reasons": [], "metrics": {"native_score": 80.0}}],
    }
    refreshed_path = diagnostics.refresh_diagnostics(tmp_path, rejudged_result)
    assert refreshed_path is not None
    assert (tmp_path / diagnostics.ORIGINAL_FILENAME).is_file()
    updated = json.loads(refreshed_path.read_text(encoding="utf-8"))
    assert updated["verdict"]["category"] == "pass"
    assert updated["rejudged"]["original"] == "report.original.json"
    assert updated["suites"][0]["status"] == "pass"
    assert updated["summary"]["failing_suites"] == 0
    assert len(updated["suites"][0]["failures"]) == 1
    assert updated["runtime_identity"]["candidate"]["precision"] == "fp16"


def test_size_budget_bounds_giant_runtime_strings_and_tiny_hard_budgets(tmp_path: Path) -> None:
    collector = diagnostics.Session()
    huge = "C" * 3_000_000
    result = {
        "model": "m-" + ("X" * 5000),
        "family": "fam",
        "operation": "text_generation",
        "task": "text_generation",
        "verdict": {"category": "acc-issue"},
        "accuracy": [{"suite": "s1", "status": "fail"}],
    }
    model = {
        "candidate": {"precision": "bf16", "checkpoint": huge, "revision": "R" * 5000},
        "reference": {"precision": "fp32"},
    }
    payload = collector.build_payload(result, model=model)
    assert len(payload["runtime_identity"]["candidate"]["checkpoint"]) <= diagnostics.MAX_STRING_CHARS + 32
    written = diagnostics.write_diagnostics(tmp_path, result, model=model, collector=collector)
    assert len(written.read_bytes()) <= diagnostics.MAX_SERIALIZED_BYTES

    # Even an extreme 10-byte budget MUST produce valid JSON strictly <= 10 bytes.
    _, tiny_text = diagnostics._enforce_size_budget(payload, max_bytes=10)
    assert len(tiny_text.encode("utf-8")) <= 10
    assert isinstance(json.loads(tiny_text), dict)


def test_lazy_token_extraction_skips_outside_session_and_avoids_corpus_copy() -> None:
    class _FakeRun:
        exit_code = 0

        def __init__(self, n: int, *, diverge_index: int | None = None) -> None:
            self._n = n
            self._diverge_index = diverge_index
            self.raw_calls = 0

        def conversation_indices(self) -> dict[str, int]:
            return {f"q-{i}": i for i in range(self._n)}

        def raw_records(self) -> list[dict]:
            self.raw_calls += 1
            out = []
            for i in range(self._n):
                tids = list(range(320))
                if self._diverge_index is not None and i == self._diverge_index:
                    tids[300] = 99999
                out.append({
                    "metadata": {"conversation_id": f"q-{i}", "session_num": i, "benchmark_phase": "profiling"},
                    "status": 200,
                    "responses": [{"text": json.dumps({"trtmc_observation": {"token_ids": tids}})}],
                })
            return out

        def accuracy_records(self) -> list[dict]:
            return [
                {"conversation_id": f"q-{i}", "expected": "A", "actual": "B" if i == 2 else "A", "passed": i != 2}
                for i in range(self._n)
            ]

    problems = [{"task": "mmlu", "gold": "A"} for _ in range(25)]
    # Outside diagnostics session: no token_ids key created.
    run_outside = _FakeRun(25, diverge_index=2)
    side_out = absolute.plugin_side(run_outside, problems)
    assert "token_ids" not in side_out

    # Inside diagnostics session: lazy lookup holds zero parsed token lists until _paired selects rows.
    run_cand = _FakeRun(25, diverge_index=2)
    run_nat = _FakeRun(25, diverge_index=None)
    with diagnostics.session():
        cand_side = absolute.plugin_side(run_cand, problems)
        nat_side = absolute.plugin_side(run_nat, problems)
        assert isinstance(cand_side["token_ids"], absolute._LazyTokenLookup)
        assert len(cand_side["token_ids"]._cache) == 0

        nat_recs = {i: {"passed": True, "unparsed": False, "actual": "A"} for i in range(25)}
        paired = absolute._paired(
            problems,
            cand_side["records"],
            nat_recs,
            candidate_tokens=cand_side["token_ids"],
            native_tokens=nat_side["token_ids"],
            collect_diagnostics=True,
        )
        # Cache cleared after _paired; late divergence at step 300 still captured on failing row 2.
        assert len(cand_side["token_ids"]._cache) == 0
        assert paired["failure_acc"].total == 1
        row = paired["failure_acc"].rows[0]
        assert row["index"] == 2
        assert row["diff"]["token_divergence"]["step"] == 300


def test_refresh_diagnostics_clears_stale_samples_and_failures_on_rerun_error(tmp_path: Path) -> None:
    orig_doc = {
        "schema_version": diagnostics.SCHEMA_VERSION,
        "model": "m",
        "verdict": {"category": "acc-issue"},
        "runtime_identity": {"platform": {}, "candidate": {"services": []}, "reference": {"services": []}},
        "summary": {"total_suites": 2, "failing_suites": 2, "error_suites": 0, "total_failures": 2, "failure_kind_counts": {"tolerance_exceeded": 2}},
        "suites": [
            {
                "suite": "recheck-target",
                "source": "task",
                "status": "fail",
                "samples": 10,
                "expected_samples": 10,
                "total_failures": 1,
                "truncated_failures": 0,
                "failure_kind_counts": {"tolerance_exceeded": 1},
                "failures": [{"index": 0, "sample_id": "0", "failure_kind": "tolerance_exceeded"}],
                "passing_controls": [{"index": 1, "sample_id": "1"}],
            },
            {
                "suite": "untouched-suite",
                "source": "absolute",
                "status": "fail",
                "samples": 5,
                "expected_samples": 5,
                "total_failures": 1,
                "truncated_failures": 0,
                "failure_kind_counts": {"tolerance_exceeded": 1},
                "failures": [{"index": 0, "sample_id": "u0", "failure_kind": "tolerance_exceeded"}],
            },
        ],
    }
    (tmp_path / diagnostics.FILENAME).write_text(json.dumps(orig_doc), encoding="utf-8")
    new_result = {
        "model": "m",
        "verdict": {"category": "error"},
        "accuracy": [
            {"suite": "recheck-target", "source": "task", "status": "error", "samples": 0, "expected_samples": 20, "error": "RuntimeError: boom"},
            {"suite": "untouched-suite", "source": "absolute", "status": "fail", "samples": 5, "expected_samples": 5},
        ],
    }
    # 1) Without rerun_suites: _merge_suite_with_entry still clears stale failures & updates sample counts.
    refreshed = diagnostics.refresh_diagnostics(tmp_path, new_result)
    assert refreshed is not None
    doc = json.loads(refreshed.read_text(encoding="utf-8"))
    by_suite = {s["suite"]: s for s in doc["suites"]}
    assert by_suite["recheck-target"]["samples"] == 0
    assert by_suite["recheck-target"]["expected_samples"] == 20
    assert by_suite["recheck-target"]["total_failures"] == 0
    assert by_suite["recheck-target"]["failures"] == []
    assert by_suite["recheck-target"]["stale_evidence_cleared"] is True
    assert by_suite["untouched-suite"]["total_failures"] == 1

    # 2) With rerun_suites={"recheck-target"} and empty collector: drops stale prior suite record completely.
    (tmp_path / diagnostics.FILENAME).write_text(json.dumps(orig_doc), encoding="utf-8")
    refreshed2 = diagnostics.refresh_diagnostics(
        tmp_path, new_result, collector=diagnostics.Session(), rerun_suites={"recheck-target"}
    )
    assert refreshed2 is not None
    doc2 = json.loads(refreshed2.read_text(encoding="utf-8"))
    by_suite2 = {s["suite"]: s for s in doc2["suites"]}
    assert by_suite2["recheck-target"]["status"] == "error"
    assert by_suite2["recheck-target"]["samples"] == 0
    assert by_suite2["recheck-target"]["total_failures"] == 0
    assert by_suite2["recheck-target"]["failures"] == []
    assert by_suite2["untouched-suite"]["total_failures"] == 1


def test_capacity_remapping_preserves_explicit_dataset_sample_ids_matching_task_slash_index() -> None:
    problems = [
        {"task": "t", "sample_id": "t/99", "gold": "A"},
        {"task": "t", "sample_id": "t/0", "gold": "A"},
        {"task": "t", "sample_id": "t/1", "gold": "A"},
    ]
    item = {"suite": "cap-id-test", "plugin": "mmlu", "gate": {"margin_points": 5.0}}
    candidate = {
        "records": {
            "greedy": {
                1: {"passed": True, "unparsed": False, "actual": "A"},
                2: {"passed": True, "unparsed": False, "actual": "A"},
            }
        },
        "rejected": {"greedy": {0: "prompt exceeds the prefill profile"}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    native = {
        "records": {
            "greedy": {
                0: {"passed": True, "unparsed": False, "actual": "A"},
                1: {"passed": True, "unparsed": False, "actual": "A"},
                2: {"passed": True, "unparsed": False, "actual": "A"},
            }
        },
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    with diagnostics.session() as collector:
        absolute.judge_in_capacity(item, problems, candidate, native)
        suite = collector.suites["cap-id-test"]
        assert [c["index"] for c in suite["passing_controls"]] == [1, 2]
        assert [c["input_boundary"]["sample_id"] for c in suite["passing_controls"]] == ["t/0", "t/1"]


def test_non_wer_corpus_regression_records_scalar_values_and_failures() -> None:
    problems = [{"sample_id": f"p-{i}", "gold": {}} for i in range(5)]
    item = {"suite": "precomp-test", "metric": "precomputed_mean", "gate": {"margin_points": 0.1}}
    candidate = {
        "observations": {"greedy": {i: {"value": 0.0} for i in range(5)}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    native = {
        "observations": {"greedy": {i: {"value": 1.0} for i in range(5)}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    with diagnostics.session() as collector:
        entry = absolute.judge_corpus(item, problems, candidate, native)
        assert entry["status"] == "fail"
        suite = collector.suites["precomp-test"]
        assert suite["total_failures"] == 5
        assert suite["failure_kind_counts"] == {"tolerance_exceeded": 5}
        assert suite["passing_controls"] == []
        first = suite["failures"][0]
        assert first["candidate_boundary"]["value"] == 0.0
        assert first["native_boundary"]["value"] == 1.0
        assert first["diff"]["value"]["delta"] == -1.0


def test_tts_duration_regression_retains_outlier_boundaries() -> None:
    problems = [{"sample_id": f"utt-{i}", "gold": "hello world"} for i in range(4)]
    cand = [{"finite": True, "dbfs": -12.0, "seconds": 10.0} for _ in range(4)]
    nat = [{"finite": True, "dbfs": -12.0, "seconds": 1.0} for _ in range(4)]
    with diagnostics.session() as collector:
        entry = intelligibility.validity(problems, cand, nat)
        assert entry["status"] == "fail"
        suite = collector.suites["tts-validity"]
        assert suite["total_failures"] == 4
        assert suite["failure_kind_counts"] == {"tolerance_exceeded": 4}
        assert len(suite["failures"]) == 4
        assert suite["failures"][0]["duration_ratio"] == 10.0
        assert suite["failures"][0]["candidate_boundary"]["seconds"] == 10.0
        assert suite["failures"][0]["native_boundary"]["seconds"] == 1.0


def test_present_malformed_wer_output_classified_as_parse_error_with_raw_boundary() -> None:
    problems = [
        {"sample_id": "utt-bad", "gold": "hello"},
        {"sample_id": "utt-ok", "gold": "world"},
    ]
    item = {"suite": "wer-malformed", "metric": "wer", "gate": {"margin_points": 1.0}}
    candidate = {
        "observations": {"greedy": {0: {"text": 3}, 1: {"text": "world"}}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    native = {
        "observations": {"greedy": {0: {"text": "hello"}, 1: {"text": "world"}}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    with diagnostics.session() as collector:
        entry = absolute.judge_corpus(item, problems, candidate, native)
        assert entry["status"] == "fail"
        suite = collector.suites["wer-malformed"]
        assert suite["failure_kind_counts"] == {"parse_error": 1}
        row = suite["failures"][0]
        assert row["failure_kind"] == "parse_error"
        assert row["candidate_boundary"]["present"] is True
        assert row["candidate_boundary"]["text_type"] == "int"
        assert row["candidate_boundary"]["text_preview"] == "3"


def test_lazy_token_lookup_parses_real_disk_aiperf_jsonl_and_clears_cache_on_error(tmp_path: Path) -> None:
    cand_dir = tmp_path / "cand_aiperf"
    nat_dir = tmp_path / "nat_aiperf"
    cand_dir.mkdir()
    nat_dir.mkdir()

    def _write_export(directory: Path, rows: list[tuple[int, list[int]]]) -> None:
        lines = []
        for idx, tids in rows:
            obs_text = json.dumps({"trtmc_observation": {"token_ids": tids}})
            rec = {"metadata": {"benchmark_phase": "profiling", "session_num": idx}, "responses": [{"text": obs_text}]}
            lines.append(json.dumps(rec))
        (directory / "profile_export_raw.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 305-token stream diverging only at step 300; real JSONL has JSON-escaped \"token_ids\" inside responses[].text.
    prefix = list(range(1, 301))
    _write_export(cand_dir, [(0, prefix + [901, 902]), (1, [1, 2, 3]), (2, [4, 5, 6])])
    _write_export(nat_dir, [(0, prefix + [801, 802]), (1, [1, 2, 3]), (2, [4, 5, 6])])

    cand_run = SimpleNamespace(directory=cand_dir, exit_code=0, raw_records=lambda: (_ for _ in ()).throw(AssertionError("should read from disk")))
    nat_run = SimpleNamespace(directory=nat_dir, exit_code=0, raw_records=lambda: (_ for _ in ()).throw(AssertionError("should read from disk")))
    cand_lookup = absolute._LazyTokenLookup(cand_run, None)
    nat_lookup = absolute._LazyTokenLookup(nat_run, None)
    problems = [
        {"task": "t", "sample_id": "s0", "prompt": "p0", "gold": "right"},
        {"task": "t", "sample_id": "s1", "prompt": "p1", "gold": "ok"},
        {"task": "t", "sample_id": "s2", "prompt": "p2", "gold": "ok"},
    ]
    candidate = {
        0: {"passed": False, "actual": "wrong", "reason": "mismatch"},
        1: {"passed": True, "actual": "ok"},
        2: {"passed": True, "actual": "ok"},
    }
    native = {
        0: {"passed": True, "actual": "right"},
        1: {"passed": True, "actual": "ok"},
        2: {"passed": True, "actual": "ok"},
    }
    with diagnostics.session():
        res = absolute._paired(
            problems,
            candidate,
            native,
            candidate_tokens=cand_lookup,
            native_tokens=nat_lookup,
            collect_diagnostics=True,
        )
        assert cand_lookup._cache == {}
        assert nat_lookup._cache == {}
        fail_row = res["failure_acc"].rows[0]
        assert fail_row["diff"]["token_divergence"]["step"] == 300
        assert fail_row["diff"]["token_divergence"]["candidate_token_id"] == 901
        assert fail_row["diff"]["token_divergence"]["native_token_id"] == 801

    # Exception inside native_tokens.prefetch must NOT escape _paired(), MUST preserve failure ledger rows/counts,
    # and MUST still clear candidate cache.
    cand_lookup2 = absolute._LazyTokenLookup(cand_run, None)

    class _BoomLookup(absolute._LazyTokenLookup):
        def prefetch(self, positions):  # type: ignore[override]
            raise RuntimeError("boom prefetch")

    boom_nat = _BoomLookup(nat_run, None)
    with diagnostics.session() as collector:
        res2 = absolute._paired(
            problems,
            candidate,
            native,
            candidate_tokens=cand_lookup2,
            native_tokens=boom_nat,
            collect_diagnostics=True,
        )
        assert res2["counts"]["native_only"] == 1
        assert res2["failure_acc"].total == 1
        assert len(res2["failure_acc"].rows) == 1
        assert res2["failure_acc"].rows[0]["sample_id"] == "t/0"
        assert cand_lookup2._cache == {}
        assert any(err["label"] == "paired_native_token_prefetch" for err in collector.diagnostic_errors)


def test_size_budget_preserves_over_300_suites_exact_final_bytes_and_compacted_refresh(tmp_path: Path) -> None:
    collector = diagnostics.Session()
    acc_entries = []
    for idx in range(305):
        name = f"suite-{idx:03d}"
        acc_entries.append({"suite": name, "source": "absolute", "status": "fail", "reasons": ["fail"]})
        collector.record_suite(
            diagnostics.build_suite_record(
                suite=name,
                source="absolute",
                benchmark="mmlu",
                metric="exact_match",
                status="fail",
                expected_samples=10,
                samples=10,
                failures=[
                    {"index": j, "sample_id": f"{name}/{j}", "failure_kind": "tolerance_exceeded", "explanation": "x" * 240}
                    for j in range(4)
                ],
                total_failures=4,
                failure_kind_counts={"tolerance_exceeded": 4},
            )
        )
    result = {
        "model": "many-suites",
        "family": "fam",
        "operation": "text_generation",
        "verdict": {"category": "acc-issue", "acc": "fail", "perf": "measured"},
        "accuracy": acc_entries,
    }
    many_dir = tmp_path / "many"
    # Budget small enough to force Stage 4 (summary_only) compaction, yet large enough to retain all 305 suite summaries.
    out_path = diagnostics.write_diagnostics(many_dir, result, collector=collector, max_bytes=105_000)
    raw = out_path.read_bytes()
    written = json.loads(raw.decode("utf-8"))
    assert len(raw) <= 105_000
    assert written["size_budget"]["compaction_stage"] == "summary_only"
    assert written["size_budget"]["final_bytes"] == len(raw)
    assert len(written["suites"]) == 305
    assert sum(int(s["total_failures"]) for s in written["suites"]) == 1220
    assert written["summary"]["total_failures"] == 1220

    # Extreme compaction dropping per-suite list must preserve aggregate failure counts on unchanged refresh
    # and mark failure_counts_unavailable on modified/rerun refresh rather than reporting 0.
    compact_dir = tmp_path / "compacted_refresh"
    tiny_collector = diagnostics.Session()
    tiny_collector.record_suite(
        diagnostics.build_suite_record(
            suite="s1",
            source="absolute",
            benchmark="mmlu",
            metric="exact_match",
            status="fail",
            expected_samples=500,
            samples=500,
            failures=[{"index": 0, "sample_id": "s1/0", "failure_kind": "tolerance_exceeded", "explanation": "x" * 100}],
            total_failures=500,
            failure_kind_counts={"tolerance_exceeded": 500},
        )
    )
    tiny_collector.record_suite(
        diagnostics.build_suite_record(
            suite="s2",
            source="absolute",
            benchmark="mmlu",
            metric="exact_match",
            status="fail",
            expected_samples=277,
            samples=277,
            failures=[{"index": 0, "sample_id": "s2/0", "failure_kind": "tolerance_exceeded", "explanation": "y" * 100}],
            total_failures=277,
            failure_kind_counts={"tolerance_exceeded": 277},
        )
    )
    tiny_result = {
        "model": "m-compact",
        "verdict": {"category": "acc-issue"},
        "accuracy": [
            {"suite": "s1", "status": "fail", "reasons": ["fail"]},
            {"suite": "s2", "status": "fail", "reasons": ["fail"]},
        ],
    }
    tiny_path = diagnostics.write_diagnostics(compact_dir, tiny_result, collector=tiny_collector, max_bytes=420)
    tiny_raw = tiny_path.read_bytes()
    written_tiny = json.loads(tiny_raw.decode("utf-8"))
    assert written_tiny["size_budget"]["suites_omitted"] is True
    assert written_tiny["size_budget"]["final_bytes"] == len(tiny_raw)

    refreshed = diagnostics.refresh_diagnostics(compact_dir, tiny_result)
    assert refreshed is not None
    refreshed_doc = json.loads(refreshed.read_text(encoding="utf-8"))
    assert refreshed_doc["summary"]["total_failures"] == 777
    assert refreshed_doc["summary"]["preserved_from_compacted_prior"] is True

    # Repeated unchanged refresh MUST continue preserving 777 (never silently resetting to 0).
    refreshed_again = diagnostics.refresh_diagnostics(compact_dir, tiny_result)
    assert refreshed_again is not None
    refreshed_again_doc = json.loads(refreshed_again.read_text(encoding="utf-8"))
    assert refreshed_again_doc["summary"]["total_failures"] == 777
    assert refreshed_again_doc["summary"]["preserved_from_compacted_prior"] is True

    # Now rejudge where s2 flipped to pass without fresh per-suite diagnostics for s1 -> unavailable (not 0!),
    # and stays unavailable across a subsequent refresh too.
    changed_dir = tmp_path / "compacted_changed"
    diagnostics.write_diagnostics(changed_dir, tiny_result, collector=tiny_collector, max_bytes=420)
    changed_result = {
        "model": "m-compact",
        "verdict": {"category": "acc-issue"},
        "accuracy": [
            {"suite": "s1", "status": "fail", "reasons": ["fail"]},
            {"suite": "s2", "status": "pass", "reasons": []},
        ],
    }
    # Refresh with tight Stage-5 budget (650 bytes) preserves per-suite compaction provenance so the
    # subsequent refresh STILL reports failure_counts_unavailable rather than resetting to 0.
    refreshed2 = diagnostics.refresh_diagnostics(changed_dir, changed_result, max_bytes=650)
    assert refreshed2 is not None
    refreshed2_doc = json.loads(refreshed2.read_text(encoding="utf-8"))
    assert refreshed2_doc["summary"]["total_failures"] is None
    assert refreshed2_doc["summary"]["failure_counts_unavailable"] is True
    assert refreshed2_doc["summary"]["prior_compacted_total_failures"] == 777

    refreshed3 = diagnostics.refresh_diagnostics(changed_dir, changed_result)
    assert refreshed3 is not None
    refreshed3_doc = json.loads(refreshed3.read_text(encoding="utf-8"))
    assert refreshed3_doc["summary"]["total_failures"] is None
    assert refreshed3_doc["summary"]["failure_counts_unavailable"] is True
    assert refreshed3_doc["summary"]["prior_compacted_total_failures"] == 777

    # Flipping ALL suite statuses to pass without fresh evidence MUST NOT fabricate total_failures=0.
    all_pass_dir = tmp_path / "compacted_all_pass"
    diagnostics.write_diagnostics(all_pass_dir, tiny_result, collector=tiny_collector, max_bytes=420)
    all_pass_result = {
        "model": "m-compact",
        "verdict": {"category": "pass"},
        "accuracy": [
            {"suite": "s1", "status": "pass", "reasons": []},
            {"suite": "s2", "status": "pass", "reasons": []},
        ],
    }
    all_pass_p = diagnostics.refresh_diagnostics(all_pass_dir, all_pass_result)
    assert all_pass_p is not None
    all_pass_doc = json.loads(all_pass_p.read_text(encoding="utf-8"))
    assert all_pass_doc["summary"]["total_failures"] is None
    assert all_pass_doc["summary"]["failure_counts_unavailable"] is True
    assert all_pass_doc["summary"]["prior_compacted_total_failures"] == 777

    # Partial fresh rerun covers s1 (42 failures) while s2 stays compacted -> summary stays unavailable until s2 is covered.
    fresh_s1 = diagnostics.Session()
    fresh_s1.record_suite(
        diagnostics.build_suite_record(
            suite="s1",
            source="absolute",
            benchmark="mmlu",
            metric="exact_match",
            status="fail",
            expected_samples=10,
            samples=10,
            failures=[{"index": 0, "sample_id": "s1/0", "failure_kind": "tolerance_exceeded", "explanation": "x"}],
            total_failures=42,
            failure_kind_counts={"tolerance_exceeded": 42},
        )
    )
    refreshed4 = diagnostics.refresh_diagnostics(changed_dir, changed_result, collector=fresh_s1, rerun_suites=["s1"])
    assert refreshed4 is not None
    refreshed4_doc = json.loads(refreshed4.read_text(encoding="utf-8"))
    s1_rec = next(s for s in refreshed4_doc["suites"] if s["suite"] == "s1")
    assert s1_rec["total_failures"] == 42
    assert "details_unavailable_compacted_prior" not in s1_rec
    assert refreshed4_doc["summary"]["total_failures"] is None
    assert refreshed4_doc["summary"]["failure_counts_unavailable"] is True

    # Rerun of a still-compacted suite with an error-only collector (no fresh suite record) MUST keep
    # failure_counts_unavailable rather than clearing it to total_failures=0!
    err_only = diagnostics.Session()
    err_only.record_error("rerun_s2_failed", RuntimeError("timeout"))
    refreshed4b = diagnostics.refresh_diagnostics(
        changed_dir, changed_result, collector=err_only, rerun_suites=["s2"]
    )
    assert refreshed4b is not None
    refreshed4b_doc = json.loads(refreshed4b.read_text(encoding="utf-8"))
    assert refreshed4b_doc["summary"]["total_failures"] is None
    assert refreshed4b_doc["summary"]["failure_counts_unavailable"] is True
    assert any(e["label"] == "rerun_s2_failed" for e in refreshed4b_doc.get("diagnostic_errors") or ())

    # Once s2 is also freshly collected, exact aggregate failure counts replace the unavailable state (and s1 stays fresh).
    fresh_s2 = diagnostics.Session()
    fresh_s2.record_suite(
        diagnostics.build_suite_record(
            suite="s2",
            source="absolute",
            benchmark="mmlu",
            metric="exact_match",
            status="pass",
            expected_samples=10,
            samples=10,
            failures=[],
            total_failures=0,
            failure_kind_counts={},
        )
    )
    refreshed5 = diagnostics.refresh_diagnostics(changed_dir, changed_result, collector=fresh_s2, rerun_suites=["s2"])
    assert refreshed5 is not None
    refreshed5_doc = json.loads(refreshed5.read_text(encoding="utf-8"))
    assert refreshed5_doc["summary"]["total_failures"] == 42
    assert "failure_counts_unavailable" not in refreshed5_doc["summary"]

    # Rejudge/refresh MUST preserve pre-existing diagnostic_errors rather than silently dropping them.
    err_dir = tmp_path / "preserve_diag_errors"
    err_collector = diagnostics.Session()
    err_collector.record_error("paired_native_token_prefetch", RuntimeError("disk hiccup"))
    err_collector.record_suite(
        diagnostics.build_suite_record(
            suite="s1",
            source="absolute",
            benchmark="mmlu",
            metric="exact_match",
            status="fail",
            expected_samples=1,
            samples=1,
            failures=[{"index": 0, "sample_id": "s1/0", "failure_kind": "tolerance_exceeded", "explanation": "x"}],
        )
    )
    err_result = {"model": "m-err", "verdict": {"category": "acc-issue"}, "accuracy": [{"suite": "s1", "status": "fail"}]}
    diagnostics.write_diagnostics(err_dir, err_result, collector=err_collector)
    refreshed_err = diagnostics.refresh_diagnostics(err_dir, err_result)
    assert refreshed_err is not None
    refreshed_err_doc = json.loads(refreshed_err.read_text(encoding="utf-8"))
    assert any(e["label"] == "paired_native_token_prefetch" for e in refreshed_err_doc.get("diagnostic_errors") or ())


def test_lazy_token_lookup_internal_scan_io_error_recorded_in_diagnostic_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trtmc_aiperf_qual import aiperf_runner

    class _RunWithDir:
        def __init__(self, directory: Path) -> None:
            self.directory = directory
            self.exit_code = 0

    def _boom_walk(*_args, **_kwargs):
        raise OSError("EIO scanning export dir")

    monkeypatch.setattr(aiperf_runner, "_walk_matching", _boom_walk)
    with diagnostics.session() as collector:
        res = absolute._paired(
            [{"task": "t", "gold": "A"}],
            {0: {"passed": False, "actual": "B"}},
            {0: {"passed": True, "actual": "A"}},
            candidate_tokens=absolute._LazyTokenLookup(_RunWithDir(tmp_path), None),
            collect_diagnostics=True,
        )
        assert res["failure_acc"].total == 1
        assert len(res["failure_acc"].rows) == 1
        assert any(err["label"] == "lazy_token_lookup_scan" for err in collector.diagnostic_errors)


def test_judge_parity_records_candidate_nan_even_when_another_sample_lacks_native() -> None:
    problems = [{"sample_id": "candidate-nan"}, {"sample_id": "native-missing"}]
    item = {
        "suite": "parity-with-native-error",
        "metric": "vector_parity",
        "gate": {"min_cosine": 0.999, "max_relative_l2": 0.02},
    }
    candidate = {"observations": {"greedy": {0: {"values": [float("nan"), 2.0]}, 1: {"values": [1.0, 2.0]}}}, "exit": 0}
    native = {"observations": {"greedy": {0: {"values": [1.0, 2.0]}}}, "exit": 0}
    with diagnostics.session() as collector:
        entry = absolute.judge_parity(item, problems, candidate, native)
        assert entry["status"] == "error"
        assert entry["passed"] is None
        suite = collector.suites["parity-with-native-error"]
        assert suite["total_failures"] == 2
        assert suite["failure_kind_counts"] == {"invalid_numeric": 1, "missing_output": 1}
        by_sid = {row["sample_id"]: row for row in suite["failures"]}
        assert by_sid["candidate-nan"]["failure_kind"] == "invalid_numeric"
        assert by_sid["native-missing"]["failure_kind"] == "missing_output"

    # Also verify same-sample candidate NaN + missing native records BOTH missing_output and invalid_numeric.
    same_problems = [{"sample_id": "same-sample"}]
    same_cand = {"observations": {"greedy": {0: {"values": [float("nan"), 2.0]}}}, "exit": 0}
    same_native = {"observations": {"greedy": {}}, "exit": 0}
    with diagnostics.session() as same_collector:
        same_entry = absolute.judge_parity(item, same_problems, same_cand, same_native)
        assert same_entry["status"] == "error"
        assert same_entry["passed"] is None
        same_suite = same_collector.suites["parity-with-native-error"]
        assert same_suite["total_failures"] == 2
        assert same_suite["failure_kind_counts"] == {"missing_output": 1, "invalid_numeric": 1}


def test_world_model_empty_video_error_still_records_frozen_candidate_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from trtmc_aiperf_qual import models as qual_models, world_model

    fake_suite = SimpleNamespace(
        name="wm-suite",
        samples=[{"sample_id": "frozen-sample", "prompt": "a"}, {"sample_id": "empty-sample", "prompt": "b"}],
    )
    monkeypatch.setattr(qual_models, "model_suite", lambda *a, **k: {})
    monkeypatch.setattr(world_model, "build_suite", lambda *a, **k: fake_suite)
    monkeypatch.setattr(world_model, "_serve_env", lambda env: {})
    monkeypatch.setattr(world_model, "generate_native", lambda *a, **k: ([(tmp_path / "n0.mp4", {}), (tmp_path / "n1.mp4", {})], "hf", "bf16", "eager"))
    monkeypatch.setattr(world_model, "generate", lambda *a, **k: [(tmp_path / "c0.mp4", {}), (tmp_path / "c1.mp4", {})])
    rows = [
        {"frames": [8, 8], "motion": [0.0, 10.0], "pixels": {"psnr": 25.0, "ssim": 0.9}},
        {"frames": [8, 0], "motion": [5.0, 0.0], "pixels": None},
    ]
    monkeypatch.setattr(
        world_model.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout=json.dumps(rows) + "\n", stderr=""),
    )
    with diagnostics.session() as collector:
        entry = world_model.run(
            {"serve_python": "python3"},
            {"family": "wm", "suites": {"wm": {}}},
            {"suite": "wm", "min_psnr_db": 5.0, "min_ssim": 0.1},
            "python3",
            tmp_path,
        )
        assert entry["status"] == "error"
        assert entry["passed"] is None
        suite = collector.suites["world-model-parity"]
        assert suite["status"] == "error"
        assert suite["total_failures"] == 2
        assert suite["failure_kind_counts"] == {"invalid_numeric": 1, "missing_output": 1}
        by_sid = {row["sample_id"]: row for row in suite["failures"]}
        assert by_sid["frozen-sample"]["failure_kind"] == "invalid_numeric"
        assert by_sid["empty-sample"]["failure_kind"] == "missing_output"


def test_rejudge_selection_cache_recovery_replaces_stale_failures_when_status_and_counts_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trtmc_aiperf_qual import cli, accuracy_recovery

    out = tmp_path / "profile-out"
    out.mkdir()
    model_doc = {
        "profile": "recover-prof",
        "family": "llm",
        "task": "chat",
        "accuracy_source": "absolute",
        "absolute": [{"suite": "mmlu", "plugin": "mmlu", "gate": {"max_drop": 0.02}}],
        "reference": {"backend": "vllm", "precision": "bf16"},
        "candidate": {"precision": "fp8"},
        "performance": {},
    }
    (out / "model.json").write_text(json.dumps(model_doc), encoding="utf-8")
    initial_report = {
        "model": "recover-prof",
        "profile": "recover-prof",
        "provenance": {},
        "accuracy": [{
            "suite": "mmlu",
            "source": "absolute",
            "benchmark": "mmlu",
            "status": "fail",
            "samples": 2,
            "expected_samples": 2,
            "gate": {"max_drop": 0.02},
            "failures": [{"sample_id": "s0", "failure_kind": "parse_error", "explanation": "stale parse"}],
        }],
        "performance": [],
        "verdict": {"category": "acc-issue", "light": "red"},
    }
    (out / "report.json").write_text(json.dumps(initial_report), encoding="utf-8")
    # Prior numerical_diagnostics.json recorded sample-0 parse_error.
    stale_sess = diagnostics.Session()
    stale_sess.record_suite(
        diagnostics.build_suite_record(
            suite="mmlu",
            source="absolute",
            benchmark="mmlu",
            metric="mmlu",
            status="fail",
            expected_samples=2,
            samples=2,
            failures=[{"index": 0, "sample_id": "s0", "failure_kind": "parse_error", "explanation": "stale parse"}],
            total_failures=1,
            failure_kind_counts={"parse_error": 1},
        )
    )
    diagnostics.write_diagnostics(out, initial_report, model=model_doc, collector=stale_sess)

    def _fake_recover(out_dir, model, report, archive):
        # Recovery re-judges mmlu inside active diagnostics.session() and finds sample-1 tolerance_exceeded
        # while status ("fail") and samples (2/2) remain identical!
        assert diagnostics.current() is not None
        diagnostics.record_suite(
            diagnostics.build_suite_record(
                suite="mmlu",
                source="absolute",
                benchmark="mmlu",
                metric="mmlu",
                status="fail",
                expected_samples=2,
                samples=2,
                failures=[{"index": 1, "sample_id": "s1", "failure_kind": "tolerance_exceeded", "explanation": "recovered diff"}],
                total_failures=1,
                failure_kind_counts={"tolerance_exceeded": 1},
            )
        )
        return {
            **report,
            "accuracy": [{
                **report["accuracy"][0],
                "failures": [{"sample_id": "s1", "failure_kind": "tolerance_exceeded", "explanation": "recovered diff"}],
            }],
            "accuracy_alignment": {"version": "v1", "suites": ["mmlu"], "runs": [], "original_responses_reused": True},
        }

    monkeypatch.setattr(accuracy_recovery, "recover", _fake_recover)
    monkeypatch.setattr(accuracy_recovery, "SelectionArchive", lambda path: object())
    rc = cli.rejudge_reports([out], selection_cache=tmp_path / "cache")
    assert rc == 0
    refreshed_doc = json.loads((out / diagnostics.FILENAME).read_text(encoding="utf-8"))
    mmlu = next(s for s in refreshed_doc["suites"] if s["suite"] == "mmlu")
    assert mmlu["failure_kind_counts"] == {"tolerance_exceeded": 1}
    assert [f["sample_id"] for f in mmlu["failures"]] == ["s1"]
    assert refreshed_doc["summary"]["failure_kind_counts"] == {"tolerance_exceeded": 1}


def test_malformed_wer_output_kept_as_parse_error_in_error_suite_and_tts_validity_isolates_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Malformed candidate on sample 0 + missing native on sample 1 -> status="error", MUST still record parse_error!
    problems = [
        {"sample_id": "utt-bad", "gold": "hello"},
        {"sample_id": "utt-miss-nat", "gold": "world"},
    ]
    item = {"suite": "wer-err-malformed", "metric": "wer", "gate": {"margin_points": 1.0}}
    candidate = {
        "observations": {"greedy": {0: {"text": 3}, 1: {"text": "world"}}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    native = {
        "observations": {"greedy": {0: {"text": "hello"}}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    with diagnostics.session() as collector:
        entry = absolute.judge_corpus(item, problems, candidate, native)
        assert entry["status"] == "error"
        suite = collector.suites["wer-err-malformed"]
        assert suite["failure_kind_counts"] == {"parse_error": 1, "missing_output": 1}
        by_idx = {row["index"]: row for row in suite["failures"]}
        assert by_idx[0]["failure_kind"] == "parse_error"
        assert by_idx[0]["candidate_boundary"]["present"] is True
        assert by_idx[0]["candidate_boundary"]["text_type"] == "int"
        assert by_idx[1]["failure_kind"] == "missing_output"

    # 2) Exception in summarize_input during TTS validity duration outlier collection must NEVER break validity().
    def _boom_input(*_args, **_kwargs):
        raise OSError("broken input summarizer")

    monkeypatch.setattr(diagnostics, "summarize_input", _boom_input)
    tts_problems = [{"sample_id": f"utt-{i}", "gold": "hello"} for i in range(4)]
    cand = [{"finite": True, "dbfs": -12.0, "seconds": 10.0} for _ in range(4)]
    nat = [{"finite": True, "dbfs": -12.0, "seconds": 1.0} for _ in range(4)]
    with diagnostics.session() as collector:
        entry = intelligibility.validity(tts_problems, cand, nat)
        assert entry["status"] == "fail"
        suite = collector.suites["tts-validity"]
        assert suite["total_failures"] == 4
        assert any(err["label"] == "tts_validity_outlier_input" for err in collector.diagnostic_errors)


def test_tts_intelligibility_and_corpus_error_preserve_missing_native_and_comparable_regressions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from trtmc_aiperf_qual import models as qual_models

    # 1) TTS intelligibility with correct candidate transcript and absent native audio:
    # formal result stays error, diagnostics MUST record missing_output and MUST NOT add incomplete pair as passing control!
    suite = SimpleNamespace(
        name="tts-repro",
        samples=[{"sample_id": "native-missing", "request": {"prompt": "hello world"}}],
    )
    transcript = {"text": "hello world", "finite": True, "seconds": 1.0, "dbfs": -10.0}
    monkeypatch.setattr(qual_models, "model_suite", lambda *a, **k: {})
    monkeypatch.setattr(intelligibility, "build_suite", lambda *a, **k: suite)
    monkeypatch.setattr(
        intelligibility,
        "generate_native",
        lambda *a, **k: ([(Path("/native"), {})], "hf", "fp32", "eager"),
    )
    monkeypatch.setattr(intelligibility, "generate", lambda *a, **k: [(Path("/candidate"), {})])
    monkeypatch.setattr(
        intelligibility,
        "_audio",
        lambda workdir, record: ("candidate.wav", 24000) if workdir == Path("/candidate") else None,
    )
    monkeypatch.setattr(intelligibility, "_serve_env", lambda *a, **k: {})
    runs = iter([
        SimpleNamespace(returncode=0, stdout=json.dumps([transcript]) + "\n", stderr=""),
        SimpleNamespace(returncode=0, stdout="[]\n", stderr=""),
    ])
    monkeypatch.setattr(intelligibility.subprocess, "run", lambda *a, **k: next(runs))
    with diagnostics.session() as collector:
        entries = intelligibility.run({"serve_python": "python"}, {}, {"suite": "tts"}, "python", Path("/unused"))
        assert entries[0]["status"] == "error"
        rec = collector.suites["tts-intelligibility"]
        assert rec["total_failures"] == 1
        assert rec["failure_kind_counts"] == {"missing_output": 1}
        assert rec["passing_controls"] == []

    # 2) Corpus error (WER) with one comparable regression, one missing native, and one passing control:
    # formal result stays error, while diagnostics retains regression, missing_output, AND passing control!
    problems = [
        {"sample_id": "regressed", "gold": "hello world"},
        {"sample_id": "native-missing", "gold": "good morning"},
        {"sample_id": "clean-control", "gold": "test pass"},
    ]
    item = {"suite": "wer-mixed-error", "metric": "wer", "gate": {"margin_points": 1.0}}
    candidate = {
        "observations": {"greedy": {0: {"text": "wrong output"}, 1: {"text": "good morning"}, 2: {"text": "test pass"}}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    native = {
        "observations": {"greedy": {0: {"text": "hello world"}, 2: {"text": "test pass"}}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    with diagnostics.session() as collector:
        entry = absolute.judge_corpus(item, problems, candidate, native)
        assert entry["status"] == "error"
        rec = collector.suites["wer-mixed-error"]
        assert rec["failure_kind_counts"] == {"tolerance_exceeded": 1, "missing_output": 1}
        by_sid = {row["sample_id"]: row for row in rec["failures"]}
        assert by_sid["regressed"]["failure_kind"] == "tolerance_exceeded"
        assert by_sid["native-missing"]["failure_kind"] == "missing_output"
        assert [c["sample_id"] for c in rec["passing_controls"]] == ["clean-control"]

    # 3) Missing candidates MUST NOT displace genuine comparable regressions from top_regressing_utterances!
    heap_problems = [{"sample_id": f"miss-{i}", "gold": "one two three four five"} for i in range(25)]
    heap_problems.append({"sample_id": "real-reg", "gold": "alpha beta gamma"})
    heap_cand = {25: {"text": "wrong beta gamma"}}
    heap_nat = {i: {"text": heap_problems[i]["gold"]} for i in range(26)}
    ledger, _, _ = diagnostics.build_utterance_ledger_with_failures(
        heap_problems, heap_cand, heap_nat, metric="wer", missed_indices=set(range(25))
    )
    assert [u["sample_id"] for u in ledger["top_regressing_utterances"]] == ["real-reg"]

    # 4) Grouped corpus metric (sts_spearman) with 1 missing native embedding alongside regressing pairs
    # (candidate Spearman -100 vs native +100): MUST preserve grouped regression & NOT label regressing pairs as controls!
    sts_problems = [
        {"sample_id": "p0a", "gold": 1.0}, {"sample_id": "p0b", "gold": 1.0},
        {"sample_id": "p1a", "gold": 2.0}, {"sample_id": "p1b", "gold": 2.0},
        {"sample_id": "p2a", "gold": 3.0}, {"sample_id": "p2b", "gold": 3.0},
        {"sample_id": "p3a", "gold": 4.0}, {"sample_id": "p3b", "gold": 4.0},
    ]
    # Native cosines increase with gold (0.0, 0.707, 1.0 -> Spearman +100);
    # Candidate cosines decrease with gold (1.0, 0.707, 0.0 -> Spearman -100).
    sts_nat_obs = {
        0: {"values": [1.0, 0.0]}, 1: {"values": [0.0, 1.0]},
        2: {"values": [1.0, 0.0]}, 3: {"values": [1.0, 1.0]},
        4: {"values": [1.0, 0.0]}, 5: {"values": [1.0, 0.0]},
        6: {"values": [1.0, 0.0]},
        # index 7 missing on native!
    }
    sts_cand_obs = {
        0: {"values": [1.0, 0.0]}, 1: {"values": [1.0, 0.0]},
        2: {"values": [1.0, 0.0]}, 3: {"values": [1.0, 1.0]},
        4: {"values": [1.0, 0.0]}, 5: {"values": [0.0, 1.0]},
        6: {"values": [1.0, 0.0]}, 7: {"values": [1.0, 0.0]},
    }
    sts_item = {"suite": "sts-error-grouped", "metric": "sts_spearman", "gate": {"margin_points": 1.0}}
    with diagnostics.session() as collector:
        sts_entry = absolute.judge_corpus(
            sts_item,
            sts_problems,
            {"observations": {"greedy": sts_cand_obs}, "exit": {"greedy": 0}, "timings": {"greedy": {}}},
            {"observations": {"greedy": sts_nat_obs}, "exit": {"greedy": 0}, "timings": {"greedy": {}}},
        )
        assert sts_entry["status"] == "error"
        rec = collector.suites["sts-error-grouped"]
        assert rec["passing_controls"] == []
        assert rec["failure_kind_counts"]["missing_output"] == 1
        assert rec["failure_kind_counts"]["tolerance_exceeded"] >= 2
        sub_metrics = rec["comparable_subset_metrics"]
        assert sub_metrics["native_score"] > 99.0
        assert sub_metrics["candidate_score"] < -99.0
        assert sub_metrics["regression"] > 199.0


def test_geneval_guards_evict_failed_samples_from_passing_controls() -> None:
    problems = [{"sample_id": "0", "prompt": "a red cube"}, {"sample_id": "1", "prompt": "a blue sphere"}]
    item = {"suite": "geneval-clip", "metric": "precomputed_mean", "gate": {"margin_points": 5.0}}
    cand_obs = {0: {"value": 0.30}, 1: {"value": 0.31}}
    nat_obs = {0: {"value": 0.30}, 1: {"value": 0.31}}
    with diagnostics.session() as collector:
        entry = absolute.judge_corpus(
            item,
            problems,
            {"observations": {"greedy": cand_obs}, "exit": {"greedy": 0}, "timings": {"greedy": {}}},
            {"observations": {"greedy": nat_obs}, "exit": {"greedy": 0}, "timings": {"greedy": {}}},
        )
        assert [c["index"] for c in collector.suites["geneval-clip"]["passing_controls"]] == [0, 1]
        updated = geneval.apply_output_guards(
            entry,
            candidate=[{"size": [64, 64], "clip_t": 0.30}, {"size": [512, 512], "clip_t": 0.31}],
            native=[{"size": [512, 512], "clip_t": 0.30}, {"size": [512, 512], "clip_t": 0.31}],
            max_clip_t_drop=0.1,
        )
        assert updated["status"] == "fail"
        rec = collector.suites["geneval-clip"]
        assert [c["index"] for c in rec["passing_controls"]] == [1]
        assert any(row.get("sample_id") == "0" for row in rec["failures"])


def test_binary_diagnostics_record_missing_native_and_missing_candidate_outputs() -> None:
    problems = [
        {"task": "qa", "gold": "42", "prompt": "what is 6*7?"},
        {"task": "qa", "gold": "10", "prompt": "what is 5+5?"},
        {"task": "qa", "gold": "3", "prompt": "what is 1+2?"},
        {"task": "qa", "gold": "9", "prompt": "what is 4+5?"},
    ]
    item = {"suite": "binary-missing-native", "plugin": "qa", "gate": {"margin_points": 1.0, "alpha": 0.05}}
    candidate = {
        "records": {
            "greedy": {
                0: {"passed": True, "unparsed": False, "actual": "42"},
                2: {"passed": True, "unparsed": False, "actual": "3"},
            }
        },
        "observations": {"greedy": {0: {"text": "42"}, 2: {"text": "3"}}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    native = {
        "records": {
            "greedy": {
                1: {"passed": True, "unparsed": False, "actual": "10"},
                2: {"passed": True, "unparsed": False, "actual": "3"},
            }
        },
        "observations": {"greedy": {1: {"text": "10"}, 2: {"text": "3"}}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    with diagnostics.session() as collector:
        entry = absolute.judge(item, problems, candidate, native)
        assert entry["status"] == "error"
        assert entry["counts"]["missing_native"] == 1
        assert entry["counts"]["trtmc_missing"] == 1
        assert entry["counts"]["missing_trtmc"] == 1
        rec = collector.suites["binary-missing-native"]
        assert rec["total_failures"] == 3
        assert rec["failure_kind_counts"] == {"missing_output": 3}
        by_sid = {row["sample_id"]: row for row in rec["failures"]}
        assert by_sid["qa/0"]["candidate_boundary"]["present"] is True
        assert by_sid["qa/0"]["native_boundary"]["present"] is False
        assert by_sid["qa/1"]["native_boundary"]["present"] is True
        assert by_sid["qa/3"]["candidate_boundary"]["present"] is False
        assert by_sid["qa/3"]["native_boundary"]["present"] is False
        assert [c["sample_id"] for c in rec["passing_controls"]] == ["qa/2"]


def test_strict_parity_error_paths_classify_capacity_rejections_before_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trtmc_aiperf_qual import gold_metrics

    def _check(c: dict, n: dict, gate: dict) -> tuple[bool | None, str]:
        if c is not n and c.get("unreadable"):
            return None, "unreadable output"
        diff = abs(float(c["values"][0]) - float(n["values"][0]))
        return diff <= float(gate["max_abs_diff"]), f"abs diff {diff:.2f}"

    monkeypatch.setitem(gold_metrics.PARITY, "family_parity", _check)

    # 1) Native-unusable error path: 205 capacity rejections (>200 cap) + 1 missing native output -> 206 total.
    problems = [{"sample_id": f"p-{i}"} for i in range(206)]
    cand = {
        "observations": {"greedy": {205: {"values": [0.0]}}},
        "rejected": {"greedy": {i: "exceeds max_seq" for i in range(205)}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    nat = {
        "observations": {"greedy": {i: {"values": [0.0]} for i in range(205)}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    with diagnostics.session() as collector:
        entry = absolute.judge_in_capacity(
            {"suite": "strict-err-native-miss", "metric": "family_parity", "gate": {"max_abs_diff": 0.1}},
            problems,
            cand,
            nat,
        )
        assert entry["status"] == "error"
        rec = collector.suites["strict-err-native-miss"]
        assert rec["total_failures"] == 206
        assert rec["failure_kind_counts"] == {"capacity_rejected": 205, "missing_output": 1}
        assert sum(rec["failure_kind_counts"].values()) == rec["total_failures"]

    # 2) Unreadable compare error path: 205 capacity rejections (>200 cap) + 1 unreadable compare -> 206 total.
    cand2 = {
        "observations": {"greedy": {205: {"values": [0.0], "unreadable": True}}},
        "rejected": {"greedy": {i: "exceeds max_seq" for i in range(205)}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    nat2 = {
        "observations": {"greedy": {i: {"values": [0.0]} for i in range(206)}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    with diagnostics.session() as collector:
        entry2 = absolute.judge_in_capacity(
            {"suite": "strict-err-unreadable", "metric": "family_parity", "gate": {"max_abs_diff": 0.1}},
            problems,
            cand2,
            nat2,
        )
        assert entry2["status"] == "error"
        rec2 = collector.suites["strict-err-unreadable"]
        assert rec2["total_failures"] == 206
        assert rec2["failure_kind_counts"] == {"capacity_rejected": 205, "parse_error": 1}
        assert sum(rec2["failure_kind_counts"].values()) == rec2["total_failures"]

    # 3) Same-index native-missing + candidate capacity rejection at index 0 (within 200 cap) and index 204 (past cap):
    # _attach_capacity_diagnostics MUST NOT overwrite the native missing_output row into a duplicate capacity_rejected!
    problems_same = [{"sample_id": f"p-{i}"} for i in range(205)]
    cand_same = {
        "observations": {"greedy": {}},
        "rejected": {"greedy": {i: "exceeds max_seq" for i in range(205)}},
        "exit": {"greedy": 0},
        "timings": {"greedy": {}},
    }
    for missing_idx in (0, 204):
        nat_same = {
            "observations": {"greedy": {i: {"values": [0.0]} for i in range(205) if i != missing_idx}},
            "exit": {"greedy": 0},
            "timings": {"greedy": {}},
        }
        with diagnostics.session() as collector:
            absolute.judge_in_capacity(
                {"suite": f"strict-overlap-{missing_idx}", "metric": "family_parity", "gate": {"max_abs_diff": 0.1}},
                problems_same,
                cand_same,
                nat_same,
            )
            rec_same = collector.suites[f"strict-overlap-{missing_idx}"]
            assert rec_same["total_failures"] == 206
            assert rec_same["failure_kind_counts"] == {"capacity_rejected": 205, "missing_output": 1}
            assert sum(rec_same["failure_kind_counts"].values()) == rec_same["total_failures"]

    # 4) All-rejected filtered suite (keep == []): total_failures MUST match sum(failure_kind_counts) == 4!
    all_rej_problems = [{"sample_id": f"t/{i}", "task": "t", "gold": "yes"} for i in range(4)]
    all_rej_cand = {
        "records": {"greedy": {}},
        "rejected": {"greedy": {i: "exceeds capacity" for i in range(4)}},
        "exit": 0,
    }
    all_rej_nat = {
        "records": {"greedy": {i: {"passed": True, "actual": "yes"} for i in range(4)}},
        "exit": 0,
    }
    with diagnostics.session() as collector:
        all_rej_entry = absolute.judge_in_capacity(
            {"suite": "all-rejected", "plugin": "t", "gate": {"margin_points": 1.0, "alpha": 0.05}},
            all_rej_problems,
            all_rej_cand,
            all_rej_nat,
        )
        assert all_rej_entry["status"] == "error"
        rec_all = collector.suites["all-rejected"]
        assert rec_all["total_failures"] == 4
        assert rec_all["truncated_failures"] == 0
        assert rec_all["failure_kind_counts"] == {"capacity_rejected": 4}
        payload = collector.build_payload({"accuracy": [all_rej_entry], "verdict": {"status": "error"}})
        assert payload["summary"]["total_failures"] == 4
        assert payload["summary"]["failure_kind_counts"] == {"capacity_rejected": 4}

    # 5) Partial overlap between failures and capacity_rejections_detail during Stage 2 compaction:
    # 70 total failures: indices 0..19 capacity_rejected (also in capacity_rejections_detail), 20..59 tolerance_exceeded,
    # plus 20..29 capacity_rejected only in capacity_rejections_detail.
    partial_suite = {
        "suite": "partial-overlap",
        "status": "fail",
        "total_failures": 70,
        "truncated_failures": 0,
        "failure_kind_counts": {"capacity_rejected": 30, "tolerance_exceeded": 40},
        "failures": [
            *[{"index": i, "failure_kind": "capacity_rejected", "explanation": "cap " + ("x" * 120)} for i in range(20)],
            *[{"index": i, "failure_kind": "tolerance_exceeded", "explanation": "tol " + ("y" * 120)} for i in range(20, 60)],
        ],
        "capacity_rejections_detail": [
            *[{"index": i, "failure_kind": "capacity_rejected", "reason": "cap " + ("z" * 120)} for i in range(30)],
        ],
        "passing_controls": [],
    }
    compacted_doc, _ = diagnostics._enforce_size_budget({"suites": [partial_suite], "summary": {}}, max_bytes=14_000)
    cs = compacted_doc["suites"][0]
    distinct_retained = {
        (r["index"], r["failure_kind"])
        for key in ("failures", "capacity_rejections_detail")
        for r in (cs.get(key) or ())
    }
    assert cs["truncated_failures"] == cs["total_failures"] - len(distinct_retained)


def test_recheck_reports_refreshes_reference_accuracy_precision_in_report_diagnostics_and_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import nullcontext
    from trtmc_aiperf_qual import cli, models, runner, services

    out = tmp_path / "run"
    out.mkdir()
    old_model = {
        "model": "demo-t2i",
        "catalog_profile": "demo-t2i-fp16",
        "family": "demo",
        "operation": "image_generation",
        "task": "ImageGeneration",
        "accuracy_source": "task",
        "candidate": {"precision": "fp16"},
        "reference": {"backend": "diffusers", "precision": "fp32", "perf_precision": "fp16", "timing_precision": "fp16", "accuracy_precision": "fp16"},
        "performance": {"suite": "s", "margin_percent": 15.0},
        "absolute": [],
        "supplementary": [{"check": "geneval", "suite": "geneval-demo"}],
    }
    new_model = {
        **old_model,
        "reference": {"backend": "diffusers", "precision": "fp32", "perf_precision": "fp16", "timing_precision": "fp16", "accuracy_precision": "fp32"},
    }
    old_report = {
        "model": "demo-t2i",
        "family": "demo",
        "operation": "image_generation",
        "task": "ImageGeneration",
        "mode": "formal",
        "platform": {"id": "plat-1"},
        "provenance": {"aiperf": "1.0", "plugins": "1.0"},
        "reference": runner.reported_reference(
            old_model["reference"],
            [{"reference": {"precision": "fp16"}, "reference_mode": "eager", "light": "green", "candidate": {"p50_ms": 10.0}}],
            [{"suite": "geneval", "source": "task", "status": "fail", "native": {"backend": "diffusers", "precision": "fp16", "mode": "eager"}}],
        ),
        "accuracy": [
            {"suite": "geneval", "source": "task", "benchmark": "geneval", "status": "fail", "samples": 1, "expected_samples": 1,
             "native": {"backend": "diffusers", "precision": "fp16", "mode": "eager"}},
        ],
        "performance": [
            {"request": "fixed", "reference_mode": "eager", "light": "green", "candidate": {"p50_ms": 10.0}, "reference": {"precision": "fp16", "p50_ms": 12.0}},
        ],
        "verdict": {"category": "acc-issue", "acc": "fail", "perf": "green"},
    }
    (out / "model.json").write_text(json.dumps(old_model), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(old_report), encoding="utf-8")
    diagnostics.write_diagnostics(out, old_report, model=old_model)

    def _fake_supplementary(environment, model, check, python, work):
        diagnostics.record_suite(
            diagnostics.build_suite_record(
                suite="geneval",
                source="task",
                benchmark="geneval",
                metric="geneval",
                status="pass",
                expected_samples=1,
                samples=1,
                failures=[],
                passing_controls=[{"index": 0, "sample_id": "0"}],
            )
        )
        return [{
            "suite": "geneval",
            "source": "task",
            "benchmark": "geneval",
            "status": "pass",
            "samples": 1,
            "expected_samples": 1,
            "passed": 1,
            "required_passes": 1,
            "native": {"backend": "diffusers", "precision": "fp32", "mode": "eager"},
        }]

    monkeypatch.setattr(models, "resolve_model", lambda profile, env: new_model)
    monkeypatch.setattr(runner, "applies", lambda check, model: True)
    monkeypatch.setattr(runner, "supplementary", _fake_supplementary)
    monkeypatch.setattr(services, "gpu_exclusive", lambda env: nullcontext())
    monkeypatch.setattr(services, "reference_python", lambda env, model: "/usr/bin/python3")

    env = SimpleNamespace(values={"work": str(tmp_path / "work")})
    rc = cli.recheck_reports([out], env)
    assert rc == 0

    updated_report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert updated_report["reference"]["accuracy_precision"] == "fp32"
    assert updated_report["reference"]["actual_accuracy_precision"] == "fp32"
    assert updated_report["reference"]["actual_perf_precision"] == "fp16"

    updated_diag = json.loads((out / diagnostics.FILENAME).read_text(encoding="utf-8"))
    assert updated_diag["runtime_identity"]["reference"]["accuracy_precision"] == "fp32"
    assert updated_diag["runtime_identity"]["reference"]["actual_accuracy_precision"] == "fp32"

    updated_md = (out / "report.md").read_text(encoding="utf-8")
    assert "perf precision fp16, accuracy precision fp32" in updated_md

    # Transition from mixed ["fp16", "fp32"] to uniform "fp32" MUST clear stale actual_accuracy_precisions!
    mixed_out = tmp_path / "run_mixed"
    mixed_out.mkdir()
    mixed_report = {
        **old_report,
        "reference": runner.reported_reference(
            new_model["reference"],
            old_report["performance"],
            [
                {"suite": "geneval", "source": "task", "status": "fail", "native": {"backend": "diffusers", "precision": "fp16", "mode": "eager"}},
                {"suite": "other", "source": "absolute", "status": "pass", "native": {"backend": "diffusers", "precision": "fp32", "mode": "eager"}},
            ],
        ),
        "accuracy": [
            {"suite": "geneval", "source": "task", "benchmark": "geneval", "status": "fail", "samples": 1, "expected_samples": 1,
             "native": {"backend": "diffusers", "precision": "fp16", "mode": "eager"}},
            {"suite": "other", "source": "absolute", "benchmark": "other", "status": "pass", "samples": 1, "expected_samples": 1,
             "native": {"backend": "diffusers", "precision": "fp32", "mode": "eager"}},
        ],
    }
    assert mixed_report["reference"]["actual_accuracy_precisions"] == ["fp16", "fp32"]
    (mixed_out / "model.json").write_text(json.dumps(old_model), encoding="utf-8")
    (mixed_out / "report.json").write_text(json.dumps(mixed_report), encoding="utf-8")
    diagnostics.write_diagnostics(mixed_out, mixed_report, model=old_model)
    prior_mixed_diag = json.loads((mixed_out / diagnostics.FILENAME).read_text(encoding="utf-8"))
    assert prior_mixed_diag["runtime_identity"]["reference"]["actual_accuracy_precisions"] == ["fp16", "fp32"]

    assert cli.recheck_reports([mixed_out], env) == 0
    uniform_report = json.loads((mixed_out / "report.json").read_text(encoding="utf-8"))
    assert "actual_accuracy_precisions" not in uniform_report["reference"]
    assert uniform_report["reference"]["actual_accuracy_precision"] == "fp32"
    uniform_diag = json.loads((mixed_out / diagnostics.FILENAME).read_text(encoding="utf-8"))
    assert "actual_accuracy_precisions" not in uniform_diag["runtime_identity"]["reference"]
    assert uniform_diag["runtime_identity"]["reference"]["actual_accuracy_precision"] == "fp32"
