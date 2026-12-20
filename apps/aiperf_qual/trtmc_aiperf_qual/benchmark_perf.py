# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Refresh benchmark timing reports from saved responses, without inference or regrading."""

from __future__ import annotations

import math
from pathlib import Path

from . import absolute, execution, judge
from .aiperf_runner import AiperfRun
from .artifacts import resolve_path, recorded_path


def refresh(out: Path, report: dict) -> dict:
    if report.get("performance_source") != "quality":
        return report
    recorded_execution = Path((report.get("execution") or {}).get("records", "execution.jsonl"))
    path = out / recorded_execution.name
    if not path.is_file():
        if not report.get("execution") and not any(item.get("out_of_capacity") for item in report.get("accuracy", [])):
            # Older aggregate-only reports can reapply the measurement verdict,
            # but cannot reconstruct a different sample selection.
            return report
        raise ValueError(f"{out}: recorded benchmark execution is unavailable")
    batches = [batch for batch in execution.read_batches(path) if not batch.get("superseded")]
    excluded = {item["suite"] for item in report.get("accuracy", [])
                if item.get("out_of_capacity") and item.get("status") != "error"}
    # Recover older classifications only from the matching original response.
    # Empty HTTP 200 answers remain wrong for accuracy, but have valid timings.
    raw, raw_by_file, recovered, classified = {}, {}, 0, 0
    for batch in batches:
        for row in batch["records"]:
            capacity = (batch["workload"] in excluded and batch["identity"].get("side") == "candidate"
                        and "capacity_rejection" not in row)
            timed = row.get("model_call_ms") is not None
            if row["output_valid"] or not (capacity or timed):
                continue
            ref = row["output_ref"]
            directory = ref["aiperf_run"]
            if ref.get("source_file") and ref.get("source_record_index") is not None:
                fkey = (directory, str(ref["source_file"]))
                if fkey not in raw_by_file:
                    import json as _json
                    run_root = resolve_path(out, directory).resolve()
                    src_path = (run_root / str(ref["source_file"])).resolve()
                    if not src_path.is_relative_to(run_root):
                        raise ValueError("saved source_file escapes run directory")
                    errs = "replace" if batch["aiperf_exit"] != 0 else "strict"
                    loaded = []
                    with open(src_path, "rb") as fh:
                        for raw_line in fh:
                            stripped = raw_line.strip()
                            if not stripped:
                                continue
                            try:
                                item = _json.loads(stripped.decode("utf-8", errors=errs))
                            except ValueError:
                                if batch["aiperf_exit"] != 0:
                                    continue
                                raise
                            if isinstance(item, dict) and (item.get("metadata") or {}).get("benchmark_phase") == "profiling":
                                loaded.append(item)
                    raw_by_file[fkey] = loaded
                source = raw_by_file[fkey][int(ref["source_record_index"])]
            else:
                if directory not in raw:
                    raw[directory] = AiperfRun(resolve_path(out, directory), batch["aiperf_exit"], []).raw_records()
                source = raw[directory][ref["record_index"]]
            payload = source.get("payload") or {}
            sha = execution._canonical_json_sha256(payload)
            metadata = source.get("metadata") or {}
            raw_sample = metadata.get("conversation_id")
            sample = (
                execution.normalize_sample_id(raw_sample)
                if raw_sample not in (None, "")
                else metadata.get("session_num", ref["record_index"])
            )
            legacy_sample = (
                metadata.get("session_num", ref["record_index"])
                if (raw_sample not in (None, "") and not raw_sample)
                else None
            )
            sample_matches = (
                str(row["sample_id"]) == str(sample)
                or (raw_sample not in (None, "") and str(row["sample_id"]) == str(raw_sample))
                or (legacy_sample is not None and str(row["sample_id"]) == str(legacy_sample))
            )
            if row["request_sha"] != sha or not sample_matches:
                raise ValueError("saved response does not match its execution identity")
            if capacity:
                row["capacity_rejection"] = absolute.capacity_rejection(source)
                classified += 1
            if (timed and (source.get("error") or {}).get("type") == "InvalidInferenceResultError"
                    and not absolute.unanswered(source) and not metadata.get("was_cancelled")):
                body = execution.response_body(source)
                ms = (body.get("trtmc_timing") or {}).get("model_call_ms")
                if ms is None or float(ms) != row["model_call_ms"] or not math.isfinite(float(ms)) or float(ms) <= 0:
                    raise ValueError("saved response does not match its execution timing")
                operation = batch["identity"].get("operation") or report.get("operation")
                row.update(valid=True, output_valid=True,
                           work=judge.work_signature(operation, execution.observation(body))
                           if operation else None)
                recovered += 1
    same_work = lambda mine, theirs: judge.work_check(  # noqa: E731
        {"work": [mine] if mine is not None else []}, {"work": [theirs] if theirs is not None else []}) is None
    evidence = execution.Session(out, {}, lambda: None, lambda value: value, same_work, batches=batches)
    performance = [item for item in report.get("performance", []) if item.get("kind") != "natural_dataset"]
    updated = {**report, "performance": [*performance, *evidence.natural_performance(report.get("accuracy", []))]}
    if recovered or classified:
        path = out / "execution.timing-recovered.jsonl"
        execution.write_batches_snapshot(path, batches)
        updated["execution"] = {**report["execution"], "records": recorded_path(out, path),
                                "timing_recovered_records": recovered}
    return updated
