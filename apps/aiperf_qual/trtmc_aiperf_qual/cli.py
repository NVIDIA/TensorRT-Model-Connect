# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""trtmc-aiperf-qual: run | run-all | summary | plan | rejudge | recheck | doctor."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import ConfigError, Environment, load_environment


def doctor(fix: bool) -> int:
    """AIPerf registers metrics only in processes that import them; a .pth hook covers every process."""
    import importlib.metadata

    import trtmc_aiperf_plugins

    checks = {"aiperf": importlib.metadata.version("aiperf"),
              "trtmc-aiperf-plugins": importlib.metadata.version("trtmc-aiperf-plugins")}
    pth = Path(sysconfig.get_paths()["purelib"]) / trtmc_aiperf_plugins.PTH_NAME
    if fix and (not pth.is_file() or pth.read_text() != trtmc_aiperf_plugins.PTH_LINE):
        pth.write_text(trtmc_aiperf_plugins.PTH_LINE)
    checks["metric_hook"] = str(pth) if pth.is_file() else "missing (run doctor --fix)"
    probe = subprocess.run([sys.executable, "-c", "from aiperf.metrics import MetricRegistry as R;"
                            "print('trtmc_model_call_time' in R.all_tags())"], capture_output=True, text=True)
    checks["metric_registered_in_fresh_process"] = probe.stdout.strip() or probe.stderr.strip()[-200:]
    alignment = subprocess.run([sys.executable, "-c",
        "from aiperf.accuracy.accuracy_record_processor import AccuracyRecordProcessor as P;"
        "print(getattr(P, '_trtmc_conversation_alignment', False))"], capture_output=True, text=True)
    checks["accuracy_alignment_in_fresh_process"] = alignment.stdout.strip() or alignment.stderr.strip()[-200:]
    print(json.dumps(checks, indent=2))
    ok = (checks["aiperf"] == "0.13.0" and pth.is_file()
          and checks["metric_registered_in_fresh_process"] == "True"
          and checks["accuracy_alignment_in_fresh_process"] == "True")
    return 0 if ok else 1


def doctor_environment(environment) -> int:
    """Paths, interpreters, serving packages, GPU, retention, and model list of a machine's environment."""
    from . import preflight, retention
    from .selection import catalog, select

    checks = preflight.check_paths(environment)
    if checks["serve_python"] == "ok" and checks["repo"] == "ok":
        checks.update(preflight.check_serving(environment))
    try:
        retention.policies(environment)
        selected, excluded = select(environment.values.get("models") or {}, catalog(environment.path("repo")))
        checks["models"] = f"ok ({len(selected)} selected, {len(excluded)} excluded)"
    except ConfigError as error:
        checks["configuration"] = f"invalid: {error}"
    print(json.dumps(checks, indent=2))
    return 1 if preflight.problems(checks) else 0


def recheck_output(out: Path, policy: dict, item: dict) -> dict | None:
    """Re-run the Perf output check on the recorded first observations with the current grader."""
    from . import judge
    from .aiperf_runner import AiperfRun

    from .runner import output_check, sampled_request

    request_name = item.get("request")
    suffix = f"-{request_name}" if request_name else ""

    def first_output(mode: str) -> Any:
        found = [path for path in sorted(out.glob(f"perf-reference-{mode}-*{suffix}/run_01"))
                 if (path / "profile_export_raw.jsonl").is_file()]
        return judge.first_observation(AiperfRun(found[-1], 0, []).raw_records()) if found else None

    mode = item["reference_mode"]
    candidate_dir = out / f"perf-candidate{suffix}" / "run_01"
    references = {name: first_output(name) for name in {mode, "eager"}}
    if references.get(mode) is None or not candidate_dir.is_dir():
        return None
    candidate = judge.first_observation(AiperfRun(candidate_dir, 0, []).raw_records())
    inputs = out / f"perf-candidate{suffix}.inputs.jsonl"
    request = json.loads(json.loads(inputs.read_text().split("\n")[0])["text"])["request"] if inputs.is_file() else {}
    match, reason = output_check(policy, candidate, references, mode, sampled_request(request))
    return {"match": match, "reason": reason}


def current_settings(model: dict, environment) -> dict:
    """The recorded model with today's judging settings (benchmark gates, which checks are informational,
    the Perf output check and margins), so a judge-only configuration change needs no rerun."""
    from . import compat, models

    try:
        current = models.resolve_model(model["catalog_profile"], environment)
    except ConfigError:
        return model
    model = compat.configuration(model)
    gates = {item["suite"]: {key: item[key] for key in ("gate", "mismatched_precision_gate") if item.get(key)}
             for item in current["absolute"]}
    absolute = [{**item, **gates.get(item["suite"], {})} for item in model.get("absolute", [])]
    judging = ("output_grader", "output_grader_params", "margin_percent", "max_ci_percent", "guard_percent",
               "not_equivalent")
    policy = {**model["performance"],
          **{key: value for key, value in current["performance"].items() if key in judging}}
    return {**model, "absolute": absolute, "supplementary": current["supplementary"],
            "accuracy_source": current["accuracy_source"], "performance": policy}


def recheck_reports(outs: Sequence[Path], environment, only: Sequence[str] = (), regenerate: bool = False) -> int:
    """Run the Task's whole-output checks (``supplementary``) again on finished results and replace
    their report entries, then rejudge; the rest of the result is kept. Generations that sent the
    same requests are reused unless ``regenerate``."""
    from . import aiperf_metrics, compat, diagnostics, execution, models
    from .runner import SUPPLEMENTARY_SUITES, applies, execution_session, reported_reference, supplementary
    from .artifacts import recorded_path, work_directory
    from .services import gpu_exclusive, reference_python

    environment = Environment({**environment.values, "native_replicas": 1, "candidate_replicas": 1,
                               "acc_mps": False, "acc_overlap": False})
    pending = []
    for out in outs:
        path = out / "report.json"
        if not path.is_file():
            continue
        recorded = compat.configuration(json.loads((out / "model.json").read_text()))
        current = models.resolve_model(recorded["catalog_profile"], environment)
        # Today's checks against today's native reference (which backend, which precisions).
        model = {**recorded, "supplementary": current["supplementary"], "reference": current["reference"]}
        checks = [{**check, "reuse_outputs": not regenerate} for check in model["supplementary"]
                  if (not only or check["check"] in only) and applies(check, model)]
        if not checks:
            continue
        retention = out / "retention.json"
        cleaned = (json.loads(retention.read_text()).get("temporary_files") or {}) if retention.is_file() else {}
        if regenerate or cleaned.get("media_recheck") == "regenerate":
            from .bundles import bundle_path
            from .config import ConfigError

            if not bundle_path(environment, model).is_file():
                raise ConfigError(f"{out}: generated files were removed or regeneration was requested, but the "
                                  "candidate bundle is missing; run the model again before recheck")
        python = reference_python(environment, model)
        pending.append((out, path, model, checks, python))
    # A later missing prerequisite must not leave earlier reports updated but unjudged.
    for out, path, model, checks, python in pending:
        result = compat.report(json.loads(path.read_text()))
        recorded = out / Path((result.get("execution") or {}).get("records", "execution.jsonl")).name
        batches = execution.read_batches(recorded) if recorded.is_file() else []
        for index, batch in enumerate(batches):
            batch["batch_id"] = index
        temporary = out / "execution.recheck.tmp.jsonl"
        temporary.unlink(missing_ok=True)
        evidence = execution_session(model, environment, out, batches=batches, records_name=temporary.name)
        previous_count = len(batches)
        entries, suites = [], set()
        informational_attempts = set()
        recheck_diag = diagnostics.Session()
        with diagnostics.session(recheck_diag), execution.session(evidence), gpu_exclusive(environment):
            for check in checks:
                start = len(evidence.batches)
                attempts = set(evidence.attempts)
                suites.update(SUPPLEMENTARY_SUITES.get(check["check"], ()))
                try:
                    entries += supplementary(environment, model, check, python, work_directory(out))
                except Exception as error:  # noqa: BLE001 - recorded like a run's phase error
                    entries.append({"suite": SUPPLEMENTARY_SUITES[check["check"]][0], "source": "task", "status": "error",
                                    "samples": 0, "passed": None, "required_passes": None,
                                    "error": f"{type(error).__name__}: {str(error)[-800:]}"})
                if check.get("informational"):
                    informational_attempts.update(evidence.attempts - attempts)
                    evidence.attempts = attempts
                    for batch in evidence.batches[start:]:
                        batch.update(informational=True, role="quality")
        for batch in evidence.batches[:previous_count]:
            replaced = informational_attempts if batch.get("informational") else evidence.attempts
            if (batch["workload"], batch["identity"].get("side")) in replaced:
                batch["superseded"] = True
        result["accuracy"] = [item for item in result.get("accuracy", []) if item.get("suite") not in suites] + entries
        measured = evidence.natural_performance(result["accuracy"])
        names = {item["request"] for item in measured}
        result["performance"] = [item for item in result.get("performance", [])
                                 if item.get("kind") != "natural_dataset" or item.get("request") not in names] + measured
        if isinstance(model.get("reference"), Mapping):
            result["reference"] = reported_reference(model["reference"], result["performance"], result["accuracy"])
        result["reference_python"] = python
        result["aiperf_metrics"] = aiperf_metrics.entries(evidence.batches)
        execution.write_batches_snapshot(temporary, evidence.batches)
        preserve_original(out)
        recorded = out / "execution.rechecked.jsonl"
        temporary.replace(recorded)
        result["execution"] = {**result.get("execution", {}), "records": recorded_path(out, recorded),
                               "timing_contract": execution.TIMING_CONTRACT, "quality_outputs_reused": True,
                               "workloads": [{"name": batch["workload"], "role": batch["role"]}
                                             for batch in evidence.batches if not batch.get("superseded")]}
        try:
            refreshed = diagnostics.refresh_diagnostics(
                out, result, model=model, collector=recheck_diag, rerun_suites=suites
            )
            if refreshed is not None:
                result["diagnostics"] = recorded_path(out, refreshed)
        except Exception as exc:  # noqa: BLE001 - diagnostic refresh must never block recheck
            result.setdefault("notes", []).append(f"numerical diagnostics refresh skipped: {type(exc).__name__}")
        path.write_text(json.dumps(result, indent=2, default=str))
        (out / "model.json").write_text(json.dumps(model, indent=2, default=str))
    return rejudge_reports(outs, environment)


ORIGINAL_REPORT = "report.original.json"


def preserve_original(out: Path) -> None:
    """Keep the report a run wrote (``report.original.json`` / ``.md``) before re-judging or re-checking
    replaces ``report.json``; the first original is never overwritten."""
    import shutil
    from . import diagnostics

    for name, original in (
        ("report.json", ORIGINAL_REPORT),
        ("report.md", "report.original.md"),
        (diagnostics.FILENAME, diagnostics.ORIGINAL_FILENAME),
    ):
        if (out / name).is_file() and not (out / original).exists():
            shutil.copy2(out / name, out / original)


def rejudge_reports(outs: Sequence[Path], environment=None, *, selection_cache: Path | None = None) -> int:
    """Re-apply the current judge to recorded statistics (no model is run); with an environment, also
    today's judging settings from the configuration. The run's own report is kept next to the result
    (``preserve_original``)."""
    from . import absolute, compat, diagnostics, judge
    from .config import CONFIG_ROOT, load_tasks
    from .report import write_report
    from .runner import (CONVERSION_PARITY, conversion_parity, expected_suites, informational_suites, mark_informational,
                         missing_results, recorded_path, smoke_verdict)

    tasks = load_tasks(CONFIG_ROOT)
    if selection_cache is not None:
        from .accuracy_recovery import SelectionArchive, recover

        archive = SelectionArchive(selection_cache)
    for out in outs:
        path = out / "report.json"
        if not path.is_file():
            continue
        result = compat.report(json.loads(path.read_text()))
        is_smoke = (result.get("mode") == "smoke"
                    or (result.get("verdict") or {}).get("category") in ("smoke-pass", "smoke-fail"))
        if not is_smoke:
            original_path = out / ORIGINAL_REPORT
            if original_path.is_file():
                try:
                    original_report = json.loads(original_path.read_text())
                except (OSError, ValueError):
                    original_report = {}
                if isinstance(original_report, dict):
                    is_smoke = (original_report.get("mode") == "smoke"
                                or (original_report.get("verdict") or {}).get("category") in ("smoke-pass", "smoke-fail"))
        model = compat.configuration(json.loads((out / "model.json").read_text()))
        if selection_cache is None and environment is None and result.get("performance_source") == "quality":
            from .benchmark_perf import refresh

            result = refresh(out, result)
            # Conversion comparison no longer rejects a low absolute native
            # score. Preserve scores and statistical margins during replay.
            changed = False
            for entry in result.get("accuracy", []):
                removed_floor = (entry.get("gate") or {}).pop("min_native", None) is not None
                changed |= removed_floor
                # Task checks (the TTS ASR round trip) carry the same non-inferiority test.
                if ((entry.get("source") in ("absolute", "task") or removed_floor)
                        and (entry.get("metrics") or {}).get("test") and entry.get("status") != "error"):
                    status, reasons = absolute.status(entry)
                    changed |= status != entry.get("status")
                    entry.update(status=status, reasons=reasons)
            result["verdict"] = judge.verdict(result, expected_suites=list(expected_suites(model)), expected_modes=0)
            if is_smoke:  # a smoke result stays a smoke result
                result["verdict"] = smoke_verdict(result)
            preserve_original(out)
            result["rejudged"] = {"time": time.time(), "original": ORIGINAL_REPORT,
                                  "benchmark_timings_refreshed": True, "accuracy_contract_preserved": not changed}
            try:
                refreshed = diagnostics.refresh_diagnostics(out, result, model=model)
                if refreshed is not None:
                    result["diagnostics"] = recorded_path(out, refreshed)
            except Exception as exc:  # noqa: BLE001 - diagnostic refresh must never block rejudge
                result.setdefault("notes", []).append(f"numerical diagnostics refresh skipped: {type(exc).__name__}")
            write_report(out, result)
            print(json.dumps({"out": str(out), **result["verdict"]}))
            continue
        recovery_collector = None
        recovered_suites: list[str] | None = None
        if selection_cache is not None:
            preserve_original(out)
            with diagnostics.session() as recovery_collector:
                result = recover(out, model, result, archive)
            recovered_suites = list((result.get("accuracy_alignment") or {}).get("suites") or ())
            if environment is None:
                # Accuracy recovery reuses the recorded contract. General rejudge
                # also derives missing/parity entries from today's configuration;
                # that must not change an unrelated result during recovery.
                fixed = {item.get("request") for item in result.get("performance", []) if item.get("gate", True)}
                result["verdict"] = judge.verdict(result, expected_suites=list(expected_suites(model)),
                    expected_modes=0 if result.get("performance_source") == "quality" else len(fixed))
                if is_smoke:  # a smoke result stays a smoke result
                    result["verdict"] = smoke_verdict(result)
                result["rejudged"] = {"time": time.time(), "original": ORIGINAL_REPORT}
                try:
                    refreshed = diagnostics.refresh_diagnostics(
                        out,
                        result,
                        model=model,
                        collector=(
                            recovery_collector
                            if (recovery_collector and (recovery_collector.suites or recovery_collector.diagnostic_errors))
                            else None
                        ),
                        rerun_suites=recovered_suites or None,
                    )
                    if refreshed is not None:
                        result["diagnostics"] = recorded_path(out, refreshed)
                except Exception as exc:  # noqa: BLE001 - diagnostic refresh must never block rejudge
                    result.setdefault("notes", []).append(f"numerical diagnostics refresh skipped: {type(exc).__name__}")
                write_report(out, result)
                print(json.dumps({"out": str(out), **result["verdict"]}))
                continue
        if environment is not None:
            model = current_settings(model, environment)
        policy = dict(model.get("performance") or {})
        # Without an environment, output-check parameters follow the current Task defaults.
        task_policy = (tasks["tasks"].get(model.get("task")) or {}).get("performance") or {}
        if environment is None and task_policy.get("output_grader") == policy.get("output_grader"):
            policy["output_grader_params"] = {**policy.get("output_grader_params", {}),
                                          **task_policy.get("output_grader_params", {})}
        for index, item in enumerate(result.get("performance", [])):
            if not item.get("gate", True) or item.get("light") == "n/a":
                continue
            check = recheck_output(out, policy, item) or item.get("output_check", {})
            verdict = judge.judge_performance(item["candidate"], item["reference"],
                                              margin_percent=float(policy.get("margin_percent", 5)),
                                              max_ci_percent=float(policy.get("max_ci_percent", 5)),
                                              guard_percent=float(policy.get("guard_percent", 0)),
                                              outputs_match=bool(check.get("match")),
                                              output_reason=str(check.get("reason", "")),
                                              not_equivalent=policy.get("not_equivalent"),
                                              candidate_precision=(model.get("reference") or {}).get("perf_precision"))
            result["performance"][index] = {key: item[key] for key in item
                                               if key in ("reference_mode", "configured_mode", "qualifying", "request",
                                                          "candidate_timing_scope", "reference_timing_scope",
                                                          "reference_backend")} | verdict
        requests = sorted({item.get("request") for item in result.get("performance", []) if item.get("gate", True)}, key=str) or [None]
        if any(item.get("gate", True) for item in result.get("performance", [])):
            from .runner import unavailable_mode

            measured = {(item.get("configured_mode", item["reference_mode"]), item.get("request"))
                        for item in result["performance"] if item.get("gate", True)}
            configured = list(policy.get("reference_modes", []))
            result["performance"] += [
                {**unavailable_mode(mode, result.get("errors", {}).get(f"reference_perf_{mode}", "not measured"),
                                    request), "qualifying": mode == configured[0]}
                for mode in configured for request in requests if (mode, request) not in measured]
        for item in result["accuracy"]:
            if item.get("source") == "absolute":  # both sides' scores are kept: re-apply today's gate
                declared = next((entry for entry in model.get("absolute", []) if entry["suite"] == item["suite"]), {})
                judged = dict(item.get("gate") or {})
                # An entry without metrics (a parity check) cannot be re-judged: it keeps the gate it was judged
                # against, the mismatched-precision one included.
                if environment is not None and declared.get("gate") and item.get("metrics"):
                    item["gate"] = dict(declared["gate"])
                if item.get("metrics") and item["status"] != "error":
                    if "counts" in item or "per_problem_regression" in item["metrics"]:  # binary: re-test
                        item["metrics"]["test"] = absolute.binary_test(item)
                    elif item["gate"] != judged:  # a corpus bootstrap needs the outputs: rerun the model
                        item["metrics"]["test"] = {"outcome": None}
                    item["status"], item["reasons"] = absolute.status(item)
            elif (item.get("source") == "task" and (item.get("metrics") or {}).get("test")
                  and item.get("status") != "error"):  # a task check's test (the TTS ASR round trip)
                item["status"], item["reasons"] = absolute.status(item)
        result["accuracy"] = [item for item in result.get("accuracy", []) if item.get("source") != "missing"]
        if model.get("accuracy_source") == "none":  # re-derived from today's output checks
            result["accuracy"] = [item for item in result["accuracy"] if item.get("suite") != CONVERSION_PARITY]
            result["accuracy"] += conversion_parity(result.get("performance", []))
        # Results the configuration no longer asks for (a retired check or suite) stay as evidence only.
        configured = set(expected_suites(model)) | informational_suites(model)
        for item in result["accuracy"]:
            item.pop("informational", None)
            if item.get("suite") not in configured:
                item["informational"] = True
        mark_informational(model, result["accuracy"])
        result["accuracy_source"] = model.get("accuracy_source", result.get("accuracy_source"))
        result["accuracy"] += missing_results(model, result["accuracy"], result.get("errors") or {})
        result["verdict"] = judge.verdict(result, expected_suites=list(expected_suites(model)),
                                          expected_modes=len(requests) if policy else 0)
        if is_smoke:  # a smoke result stays a smoke result
            result["verdict"] = smoke_verdict(result)
        preserve_original(out)
        result["rejudged"] = {"time": time.time(), "original": ORIGINAL_REPORT}
        try:
            refreshed = diagnostics.refresh_diagnostics(
                out,
                result,
                model=model,
                collector=(
                    recovery_collector
                    if (recovery_collector and (recovery_collector.suites or recovery_collector.diagnostic_errors))
                    else None
                ),
                rerun_suites=recovered_suites or None,
            )
            if refreshed is not None:
                result["diagnostics"] = recorded_path(out, refreshed)
        except Exception as exc:  # noqa: BLE001 - diagnostic refresh must never block rejudge
            result.setdefault("notes", []).append(f"numerical diagnostics refresh skipped: {type(exc).__name__}")
        write_report(out, result)
        print(json.dumps({"out": str(out), **result["verdict"]}))
    return 0


IGNORE_HELP = ("run the named --profile even when an exclusion leaves it out (config/tasks.yaml, "
               "config/exclusions.yaml, the platform or the machine): diagnostics, not a qualification run")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trtmc-aiperf-qual", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="build (when missing), qualify quality and performance, apply bundle retention")
    run.add_argument("--profile", required=True, help="catalog profile; its configuration is derived")
    run.add_argument("--ignore-exclusions", action="store_true", help=IGNORE_HELP)
    run.add_argument("--environment", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--smoke", action="store_true", help="one problem per benchmark and one timed request: "
                                                          "validates the pipeline, never a verdict "
                                                          "(results in <out's directory>/smoke/<out's name>)")
    batch = commands.add_parser("run-all", help="run this machine's model list (environment 'models', "
                                                "or --profile ...) in sequence")
    batch.add_argument("--environment", type=Path, required=True)
    batch.add_argument("--out-root", type=Path, required=True, help="one output directory per profile below it")
    batch.add_argument("--profile", action="append", help="only these profiles (names or glob patterns), held to "
                                                          "the same exclusions as the machine's list")
    batch.add_argument("--ignore-exclusions", action="store_true", help=IGNORE_HELP)
    batch.add_argument("--shard", help="INDEX/COUNT: this host's share (profiles sharing a checkpoint stay together)")
    batch.add_argument("--assignment", type=Path, help="a frozen multi-host assignment (`assign`): run --host's "
                                                      "profiles in its order")
    batch.add_argument("--host", help="this host's name in --assignment or --fragment")
    batch.add_argument("--campaign", help="a campaign run as fragments (a coordinator hands profiles to hosts as "
                                          "they free up): its identifier, with --fragment and --host")
    batch.add_argument("--fragment", help="this fragment of --campaign (one attempt at the given --profile list, "
                                          "in that order, in an --out-root of its own)")
    batch.add_argument("--rerun", action="store_true", help="rerun profiles that already have a result")
    batch.add_argument("--ledger", type=Path, help="this run's ledger (JSON: profile -> predicted seconds): each AIPerf "
                                                   "run's deadline is three times its profile's time, at least ten "
                                                   "minutes (default: 12 hours)")
    batch.add_argument("--smoke", action="store_true", help="smoke mode (results under <out-root>/smoke)")
    batch.add_argument("--no-prefetch", action="store_true",
                       help="do not download the next checkpoint during a run (lower disk peak)")
    merge = commands.add_parser("summary", help="merge result roots (for example one per host) into Markdown")
    merge.add_argument("roots", nargs="+",
                       help="result roots: local paths or [NAME=][USER@]HOST:/PATH (fetched over ssh)")
    merge.add_argument("--output", type=Path, help="write here instead of stdout")
    merge.add_argument("--ssh", default="ssh", help="ssh command for remote roots (options such as -J or -i)")
    merge.add_argument("--baseline", action="append", default=[],
                       help="result roots of a previous run: TRTMC p50 slower by >5%% is noted as a regression")
    merge.add_argument("--html", type=Path, help="also write a failure-first HTML report here (remote evidence "
                                                   "is fetched next to it)")
    merge.add_argument("--title", default="TRTMC vs native qualification", help="the HTML report's title")
    merge.add_argument("--link", action="append", default=[], metavar="LABEL=HREF",
                       help="a related page linked under the HTML report's title (for example an appendix)")
    merge.add_argument("--appendix", action="append", default=[], type=Path, metavar="ROOT",
                       help="result roots of reruns (an appendix): each rerun profile's result is shown under its "
                            "reason in the HTML report; the matrix itself stays as run")
    merge.add_argument("--assignment", type=Path, help="a formal multi-host run: refuse to merge unless the roots "
                                                      "pass merge-check against this assignment")
    merge.add_argument("--manifest", type=Path, help="a campaign run as fragments: refuse to merge unless the "
                                                    "roots pass merge-check against this manifest, and merge only "
                                                    "its accepted fragments")
    merge.add_argument("--smoke", action="store_true", help="with --assignment or --manifest: the roots hold smoke "
                                                           "results")
    split = commands.add_parser("assign", help="freeze the formal run's profile -> host assignment from a ledger")
    split.add_argument("--environment", type=Path, required=True)
    split.add_argument("--profile", action="append", help="only these profiles (names or glob patterns)")
    split.add_argument("--ignore-exclusions", action="store_true", help=IGNORE_HELP)
    split.add_argument("--ledger", type=Path, required=True, help="JSON: profile -> predicted seconds")
    split.add_argument("--host", action="append", required=True, help="host names, in tie order")
    split.add_argument("--output", type=Path, required=True)
    merge_check = commands.add_parser("merge-check", help="verify that hosts' result roots form the assignment's "
                                                          "matrix (or the manifest's campaign): disjoint, complete, "
                                                          "formal, same campaign inputs")
    against = merge_check.add_mutually_exclusive_group(required=True)
    against.add_argument("--assignment", type=Path)
    against.add_argument("--manifest", type=Path, help="JSON: {campaign, expected: [profiles], accepted: [fragments]}")
    merge_check.add_argument("--smoke", action="store_true", help="check smoke roots (results of run-all --smoke)")
    merge_check.add_argument("roots", nargs="+", type=Path)
    plan = commands.add_parser("plan", help="print the derived configuration of this machine's models "
                                            "(and its exclusions)")
    plan.add_argument("--environment", type=Path, required=True)
    plan.add_argument("--profile", action="append", help="only these profiles (names or glob patterns)")
    plan.add_argument("--ignore-exclusions", action="store_true", help=IGNORE_HELP)
    order = commands.add_parser("order-check", help="time each profile's performance requests in both orders: the order "
                                                    "effect before a formal run")
    order.add_argument("--environment", type=Path, required=True)
    order.add_argument("--profile", action="append", required=True)
    order.add_argument("--out-root", type=Path, required=True, help="<out-root>/<profile>/order.json")
    matrix = commands.add_parser("matrix", help="the execution matrix: one CSV row per ready profile with its "
                                                "native path, environment, workloads, and checks")
    matrix.add_argument("--environment", type=Path, required=True)
    matrix.add_argument("--profile", action="append", help="only these profiles (names or glob patterns)")
    matrix.add_argument("--ignore-exclusions", action="store_true", help=IGNORE_HELP)
    matrix.add_argument("--output", type=Path, help="write the CSV here instead of stdout")
    rejudge = commands.add_parser("rejudge", help="recompute Perf lights and verdicts of existing reports")
    rejudge.add_argument("outs", nargs="+", type=Path, help="qualification output directories")
    rejudge.add_argument("--environment", type=Path,
                         help="also apply today's judging settings (gates, informational checks, Perf output check)")
    rejudge.add_argument("--selection-cache", type=Path,
                         help="recompute plugin accuracy from saved responses and original cached input selections")
    recheck = commands.add_parser("recheck", help="run the Task's whole-output checks again on finished results "
                                                  "(GenEval, MagicBrush, latent replay parity, TTS intelligibility)")
    recheck.add_argument("outs", nargs="+", type=Path, help="qualification output directories")
    recheck.add_argument("--environment", type=Path, required=True)
    recheck.add_argument("--check", action="append", default=[], help="only these checks (default: all)")
    recheck.add_argument("--regenerate", action="store_true",
                         help="render again instead of reusing generations that sent the same requests")
    check = commands.add_parser("doctor", help="verify AIPerf, plugins, the metric hook, and (--environment) "
                                               "this machine's environment file")
    check.add_argument("--fix", action="store_true")
    check.add_argument("--environment", type=Path, help="also check paths, interpreters, GPU, and model list")
    pf = commands.add_parser("preflight", help="verify family DSOs, real ref-env compatibility, and dataset plans "
                                               "before launching a qualification campaign")
    pf.add_argument("--environment", type=Path, required=True)
    pf.add_argument("--profile", action="append", help="only these profiles (names or glob patterns)")
    pf.add_argument("--ignore-exclusions", action="store_true", help=IGNORE_HELP)
    pf.add_argument("--prepare-env", action="store_true",
                    help="materialize missing reference environments so compatibility runs inside the actual ref-env")
    pf.add_argument("--skip-datasets", action="store_true", help="skip dataset plan sample-count validation")
    pf.add_argument("--online", action="store_true", help="allow HF Hub network fetches during compatibility probes")
    text = commands.add_parser("text-profile", help="profile text through trtmc-server without qualification verdicts")
    text.add_argument("--environment", type=Path, required=True)
    text.add_argument("--config", type=Path, required=True)
    text.add_argument("--out", type=Path, required=True)
    endpoints = commands.add_parser("endpoint-models", help="inventory every checkpoint for a native endpoint group")
    endpoints.add_argument("--repo", type=Path, required=True)
    endpoints.add_argument("--group", choices=("embeddings", "reranking", "transcription", "detection", "vision", "images", "image-edit", "videos"), required=True)
    for name, description in (("image-profile", "text-to-image"), ("image-edit-profile", "image editing"), ("video-profile", "text-to-video")):
        images = commands.add_parser(name, help=f"verify and profile one existing {description} bundle")
        images.add_argument("--environment", type=Path, required=True)
        images.add_argument("--profile", required=True)
        images.add_argument("--bundle", type=Path, required=True)
        images.add_argument("--inputs", type=Path, required=True)
        images.add_argument("--out", type=Path, required=True)
        images.add_argument("--request-count", type=int, default=5)
        images.add_argument("--warmup-request-count", type=int, default=1)
    endpoint_run = commands.add_parser("endpoint-profile", help="verify and profile one built native endpoint model")
    endpoint_run.add_argument("--environment", type=Path, required=True)
    endpoint_run.add_argument("--profile", required=True)
    endpoint_run.add_argument("--bundle", type=Path, required=True)
    endpoint_run.add_argument("--inputs", type=Path, required=True)
    endpoint_run.add_argument("--out", type=Path, required=True)
    endpoint_run.add_argument("--max-output-tokens", type=int, default=120)
    endpoint_run.add_argument("--tokenizer", help="AIPerf client tokenizer name or prepared local directory")
    endpoint_run.add_argument("--tokenizer-revision", help="revision of an explicitly selected client tokenizer")
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "video-profile":
            from .video_profile import profile as video_profile

            print(json.dumps(video_profile(load_environment(arguments.environment), arguments.profile,
                arguments.bundle, arguments.inputs, arguments.out, requests=arguments.request_count,
                warmup=arguments.warmup_request_count), indent=2))
            return 0
        if arguments.command in {"image-profile", "image-edit-profile"}:
            from .image_profile import profile as image_profile

            print(json.dumps(image_profile(load_environment(arguments.environment), arguments.profile,
                arguments.bundle, arguments.inputs, arguments.out, requests=arguments.request_count,
                warmup=arguments.warmup_request_count,
                group="image-edit" if arguments.command == "image-edit-profile" else "images"), indent=2))
            return 0
        if arguments.command == "endpoint-profile":
            from .endpoint_profile import profile as endpoint_profile

            result = endpoint_profile(load_environment(arguments.environment), arguments.profile,
                                      arguments.bundle, arguments.inputs, arguments.out,
                                      token_limit=arguments.max_output_tokens, tokenizer=arguments.tokenizer,
                                      tokenizer_revision=arguments.tokenizer_revision)
            print(json.dumps(result, indent=2))
            return 0
        if arguments.command == "endpoint-models":
            from .endpoint_catalog import print_inventory

            print_inventory(arguments.repo, arguments.group)
            return 0
        if arguments.command == "text-profile":
            from .text_profile import profile

            result = profile(load_environment(arguments.environment), arguments.config, arguments.out)
            print(json.dumps({"out": str(arguments.out), "runs": len(result["runs"])}))
            return int(any(run["exit_code"] for run in [*result["runs"], *result.get("reference_runs", [])]))
        if arguments.command == "doctor":
            code = doctor(arguments.fix)
            if arguments.environment:
                code = max(code, doctor_environment(load_environment(arguments.environment)))
            return code
        if arguments.command == "recheck":
            return recheck_reports(arguments.outs, load_environment(arguments.environment), arguments.check,
                                   arguments.regenerate)
        if arguments.command == "rejudge":
            return rejudge_reports(arguments.outs, load_environment(arguments.environment)
                                   if arguments.environment else None, selection_cache=arguments.selection_cache)
        if arguments.command == "merge-check":
            from .split import accepted_roots, fragment_merge_check, informational_differences, merge_check

            mode = "smoke" if arguments.smoke else "formal"
            roots = arguments.roots
            if arguments.manifest:
                manifest = json.loads(arguments.manifest.read_text())
                problems = fragment_merge_check(manifest, roots, mode)
                roots = accepted_roots(manifest, roots)
            else:
                problems = merge_check(json.loads(arguments.assignment.read_text()), roots, mode)
            print("\n".join(problems) if problems else
                  "the roots form the " + ("manifest's campaign" if arguments.manifest else "assignment's matrix"))
            for note in informational_differences(roots):
                print(f"note: {note}")
            return 1 if problems else 0
        if arguments.command == "summary":
            import tempfile

            from .campaign import fetch_roots, run_context, summary

            with tempfile.TemporaryDirectory(prefix="trtmc-aiperf-summary-") as fetched:
                store = arguments.html.parent / f"{arguments.html.stem}-evidence" if arguments.html else Path(fetched)
                roots = fetch_roots(arguments.roots, arguments.ssh, store, evidence=bool(arguments.html))
                if arguments.assignment and arguments.manifest:
                    print("trtmc-aiperf-qual: --assignment and --manifest exclude each other", file=sys.stderr)
                    return 2
                if arguments.assignment or arguments.manifest:
                    from .split import accepted_roots, fragment_merge_check, merge_check

                    mode = "smoke" if arguments.smoke else "formal"
                    if arguments.manifest:
                        manifest = json.loads(arguments.manifest.read_text())
                        problems = fragment_merge_check(manifest, roots, mode)
                        roots = accepted_roots(manifest, roots)  # a superseded fragment is left out
                    else:
                        problems = merge_check(json.loads(arguments.assignment.read_text()), roots, mode)
                    if problems:
                        print("\n".join(["trtmc-aiperf-qual: the roots do not merge:", *problems]), file=sys.stderr)
                        return 1
                    from .split import informational_differences

                    for note in informational_differences(roots):
                        print(f"trtmc-aiperf-qual: note: {note}", file=sys.stderr)
                baseline = fetch_roots(arguments.baseline, arguments.ssh, Path(fetched) / "baseline")
                text, counts = summary(roots, baseline)
                if arguments.html:
                    from .campaign import annotate_regressions, collect
                    from .report_html import render

                    rows, _, rank = collect(roots)
                    if baseline:
                        annotate_regressions(rows, collect(baseline)[0])
                    links = [tuple(link.split("=", 1)) for link in arguments.link]
                    if any(len(link) != 2 for link in links):
                        print("trtmc-aiperf-qual: --link takes LABEL=HREF", file=sys.stderr)
                        return 2
                    from .campaign import signal

                    reruns = {profile: signal(row) for profile, row in collect(arguments.appendix)[0].items()
                              if profile in rows} if arguments.appendix else {}
                    render(rows, counts, rank, arguments.html, title=arguments.title, context=run_context(roots),
                           links=links, reruns=reruns)
            if arguments.output:
                arguments.output.write_text(text)
                print(json.dumps(dict(counts)))
            else:
                print(text, end="")
            return 0
        environment = load_environment(arguments.environment)
        environment.values["environment_file"] = str(arguments.environment.resolve())  # for reproduction commands
        if getattr(arguments, "ledger", None):
            environment.values["run_ledger"] = str(arguments.ledger.resolve())
        if getattr(arguments, "smoke", False):
            environment.values["smoke"] = True
        if environment.values.get("hf_hub_cache"):  # tokenizers loaded here use the managed cache too
            os.environ["HF_HUB_CACHE"] = str(environment["hf_hub_cache"])
        from .models import resolve_model

        def machine_list() -> tuple[list[str], list[dict]]:
            """The profiles to run (--profile, else the environment's model list) and the excluded ones."""
            from .selection import machine_run_list

            return machine_run_list(environment, arguments.profile, ignore_exclusions=arguments.ignore_exclusions)

        if arguments.command == "run-all":
            from . import preflight
            from .campaign import exit_code, parse_shard, run_all, set_aside, shard, write_exclusions, write_plan

            serve_python = environment.values.get("serve_python")
            if serve_python and Path(str(serve_python)).is_file():
                missing = preflight.missing_serve_packages(environment)
                if missing:  # stop before the campaign: every native reference that needs one would fail
                    print(f"trtmc-aiperf-qual: serve_python cannot import the serving packages: {missing}; install "
                          "apps/perf_serving/requirements.txt into it (apps/aiperf_qual/setup.sh)", file=sys.stderr)
                    return 2
            if arguments.campaign or arguments.fragment:
                if not (arguments.campaign and arguments.fragment and arguments.host and arguments.profile):
                    raise ConfigError("a fragment needs --campaign, --fragment, --host and its --profile list")
                if arguments.assignment or arguments.shard:
                    raise ConfigError("--fragment excludes --assignment and --shard")
            names, excluded = machine_list()
            if arguments.smoke and arguments.out_root.name != "smoke":  # never mixed with formal results
                arguments.out_root = arguments.out_root / "smoke"
            write_exclusions(arguments.out_root, excluded)
            for item in excluded:
                print(json.dumps({**item, "category": "excluded"}), flush=True)
            models, config_errors = [], []
            for name in names:
                try:
                    models.append(resolve_model(name, environment))
                except ConfigError as error:
                    config_errors.append({"profile": name, "reason": str(error)})
                    print(json.dumps({"profile": name, "category": "config-error", "reason": str(error)}), flush=True)
                    # An older result must not stand in for a profile that no longer configures: the summary
                    # takes a result directory over the plan's configuration error.
                    set_aside(arguments.out_root / name)
            if arguments.shard:
                models = shard(models, *parse_shard(arguments.shard))
            extra = None
            if arguments.assignment or arguments.fragment:
                from .split import campaign_inputs, check_resume, digest, fragment_plan, host_models, set_aside_results

                if arguments.fragment:
                    extra = fragment_plan(arguments.campaign, arguments.fragment, str(arguments.host), environment)
                else:
                    assignment = json.loads(arguments.assignment.read_text())
                    models = host_models(assignment, str(arguments.host), models)
                    extra = {"host": arguments.host, "assignment": digest(assignment),
                             "inputs": campaign_inputs(environment)}
                if arguments.rerun:
                    set_aside_results(arguments.out_root)
                else:
                    check_resume(arguments.out_root, extra)
            write_plan(arguments.out_root, [model["model"] for model in models], config_errors, extra)
            records = run_all(environment, models, arguments.out_root, rerun=arguments.rerun,
                              prefetch_next=not arguments.no_prefetch,
                              keep_order=bool(arguments.assignment or arguments.fragment))
            return exit_code(records, config_errors, smoke=arguments.smoke)
        if arguments.command == "assign":
            from .split import assign

            names, _ = machine_list()
            models = []
            for name in names:
                try:
                    models.append(resolve_model(name, environment))
                except ConfigError as error:
                    print(json.dumps({"profile": name, "category": "config-error", "reason": str(error)}), flush=True)
            assignment = assign(models, json.loads(arguments.ledger.read_text()), arguments.host)
            arguments.output.write_text(json.dumps(assignment, indent=2) + "\n")
            print(json.dumps({"hosts": {host: len(names) for host, names in assignment["hosts"].items()},
                              "predicted_h": {host: round(seconds / 3600, 2)
                                              for host, seconds in assignment["predicted_s"].items()}}))
            return 0
        if arguments.command == "order-check":
            from .bundles import ensure_bundle
            from .runner import order_check
            from .services import reference_python

            for name in arguments.profile:
                out = arguments.out_root / name
                out.mkdir(parents=True, exist_ok=True)
                model = resolve_model(name, environment)
                build = ensure_bundle(environment, model, out, reference_python(environment, model))  # reused if built
                (out / "build.json").write_text(json.dumps(build, indent=2))
                if build["status"] == "failed":
                    failed_order = {
                        "model": name,
                        "status": "build-failed",
                        "order_effect": None,
                        "largest": None,
                        "above_limit": None,
                        "problems": [str(build.get("reason") or "bundle build failed")],
                    }
                    (out / "order.json").write_text(json.dumps(failed_order, indent=2, default=str))
                    print(json.dumps({"model": name, "status": "build-failed", "reason": build.get("reason")}), flush=True)
                    continue
                result = order_check(environment, model, out)
                print(json.dumps({key: result.get(key) for key in ("model", "status", "order_effect", "speedup_effect",
                                                                   "largest", "problems")}),
                      flush=True)
            return 0
        if arguments.command == "matrix":
            from .matrix import write_matrix

            names, _ = machine_list()
            return write_matrix(environment, names, arguments.output)
        if arguments.command == "preflight":
            from . import preflight

            names, excluded = machine_list()
            overall = 0
            for item in excluded:
                print(json.dumps({**item, "status": "excluded", "category": "excluded"}), flush=True)
            if arguments.profile and excluded:
                overall = max(overall, 2)
            for name in names:
                try:
                    model = resolve_model(name, environment)
                except ConfigError as error:
                    print(json.dumps({"profile": name, "status": "fail", "phase": "support_resolution",
                                      "problems": [str(error)]}), flush=True)
                    overall = max(overall, 2)
                    continue
                try:
                    report = preflight.preflight_model(
                        environment,
                        model,
                        prepare_env=arguments.prepare_env,
                        check_datasets=not arguments.skip_datasets,
                        offline=not arguments.online,
                    )
                except Exception as error:  # noqa: BLE001 - isolate per-profile failures across the batch
                    report = {
                        "profile": name,
                        "family": model.get("family"),
                        "task": model.get("task"),
                        "status": "fail",
                        "skipped_checks": [],
                        "checks": {},
                        "problems": [f"{type(error).__name__}: {error}"[:400]],
                    }
                print(json.dumps(report), flush=True)
                if report["status"] in ("fail", "blocked"):
                    overall = max(overall, 1)
            return overall
        if arguments.command == "plan":
            from .runner import applies, native_modes, quality_only

            names, excluded = machine_list()
            for item in excluded:
                print(json.dumps({"profile": item["profile"], "task": item["task"], "excluded": item["reason"],
                                  "source": item["source"]}))
            for name in names:
                try:
                    model = resolve_model(name, environment)
                    print(json.dumps({"profile": name, "task": model["task"], "operation": model["operation"],
                                      "backend": model["reference"]["backend"],
                                      "accuracy_source": model["accuracy_source"],
                                      "benchmarks": [item["suite"] for item in model["absolute"]],
                                      "supplementary": [item["check"] for item in model["supplementary"]
                                                        if not item.get("informational") and applies(item, model)],
                                      "perf_request": "quality" if quality_only(model) else
                                                      model["performance"]["suite"]["source"]["kind"],
                                      "bundle": model["candidate"]["bundle"],
                                      "modes": native_modes(model["reference"]) if quality_only(model) else
                                               model["performance"]["reference_modes"]}))
                except ConfigError as error:
                    print(json.dumps({"profile": name, "error": str(error)}))
            return 0
        from .campaign import run_one

        if not arguments.ignore_exclusions:
            from .selection import machine_run_list

            _, excluded = machine_run_list(environment, [arguments.profile])
            if excluded:
                item = excluded[0]
                print(f"trtmc-aiperf-qual: {item['profile']} is excluded ({item['source']}): {item['reason']}; "
                      "--ignore-exclusions runs it anyway", file=sys.stderr)
                return 2
        if arguments.smoke and arguments.out.parent.name != "smoke":  # as run-all: <dir>/smoke/<profile>
            arguments.out = arguments.out.parent / "smoke" / arguments.out.name
        record = run_one(environment, resolve_model(arguments.profile, environment), arguments.out)
        print(json.dumps({"report": str(arguments.out / "report.md"), **record}))
        complete_measurement = (record["category"] == "measured" and record.get("acc") == "pass"
                                and record.get("perf") == "measured")
        return 0 if record["category"] in ("pass", "smoke-pass") or complete_measurement else 1
    except ConfigError as error:
        print(f"trtmc-aiperf-qual: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
