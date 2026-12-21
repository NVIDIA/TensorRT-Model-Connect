# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for torch.compile compile-budget circuit breaking, 2-sample probing, process-tree kill, and fail-fast."""

from __future__ import annotations

import errno
import http.server
import json
import os
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trtmc_aiperf_qual import absolute, aiperf_runner, campaign, cancel, execution, generation, runner, services
from trtmc_aiperf_qual.config import ConfigError, Environment


@contextmanager
def _local_server(handler_cls):
    class ReusableServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = ReusableServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", port
    finally:
        server.shutdown()
        server.server_close()


def test_quality_only_metric_and_plugin_models_select_two_distinct_compile_probes():
    service = {
        "url": "http://127.0.0.1:8900",
        "info": {"base_request": {"prompt": "one two three four five six", "max_new_tokens": 64}},
    }

    # 1. Metric quality_only suite: picks sample 0 and the most size-distinct sample, spanning multiple suites.
    metric_model = {
        "operation": "classify",
        "absolute": [{"suite": "img1", "metric": "top1"}, {"suite": "img2", "metric": "top1"}],
    }
    metric_plans = {
        "img1": [{"task": "img1", "gold": 0, "request": {"text": "short"}}],
        "img2": [{"task": "img2", "gold": 2, "request": {"text": "a much longer input sample for dynamic shape recompile"}}],
    }
    metric_probes = absolute.select_compile_probes(metric_model, metric_plans, service, probe_request=None)
    assert len(metric_probes) == 2
    assert metric_probes[0] == ("/v1/tasks/classify", {"request": {"text": "short"}})
    assert metric_probes[1] == (
        "/v1/tasks/classify",
        {"request": {"text": "a much longer input sample for dynamic shape recompile"}},
    )

    # 2. Plugin quality_only chat benchmark: picks 2 distinct prompts (never identical duplicates when distinct exists).
    chat_model = {"operation": "generate", "absolute": [{"suite": "mmlu", "plugin": "mmlu", "endpoint": "chat"}]}
    chat_plans = {
        "mmlu": [
            {"task": "t", "gold": "A", "probe_prompt": "x", "generation_size": 8},
            {"task": "t", "gold": "A", "probe_prompt": "x", "generation_size": 8},
            {"task": "t", "gold": "B", "probe_prompt": "y", "generation_size": 8},
        ]
    }
    chat_probes = absolute.select_compile_probes(chat_model, chat_plans, service, probe_request=None)
    assert len(chat_probes) == 2
    assert chat_probes[0][0] == "/v1/chat/completions"
    assert chat_probes[0][1]["max_tokens"] == 8
    assert chat_probes[1][1]["max_tokens"] == 8
    assert chat_probes[0][1]["messages"][0]["content"] != chat_probes[1][1]["messages"][0]["content"]

    # 3. Completions plugin fallback to server base_request sends safe scalar overrides + strictly shorter variant.
    comp_model = {
        "operation": "generate",
        "candidate": {"max_sequence_length": 512},
        "absolute": [{"suite": "mmlu", "plugin": "mmlu", "endpoint": "completions"}],
    }
    fallback_probes = absolute.select_compile_probes(comp_model, {"mmlu": [{"task": "t", "gold": "A"}]}, service)
    assert len(fallback_probes) == 2
    assert fallback_probes[0][1]["request"] == {"max_new_tokens": absolute.COMPILE_PROBE_MAX_TOKENS}
    alt_prompt = fallback_probes[1][1]["request"]["prompt"]
    assert len(alt_prompt) < len(service["info"]["base_request"]["prompt"])
    assert fallback_probes[1][1]["request"]["max_new_tokens"] == absolute.COMPILE_PROBE_MAX_TOKENS


def test_plan_reads_generation_size_from_benchmark_problem_metadata(monkeypatch):
    """P1-02: AIPerf BenchmarkProblem stores generation_size in metadata['generation_size']."""
    import types

    fake_problem = SimpleNamespace(
        task="mmlu_math",
        ground_truth="A",
        prompt="2 + 2 = ?",
        raw_messages=None,
        metadata={"generation_size": 8},
    )
    fake_benchmarks = types.ModuleType("trtmc_aiperf_plugins.benchmarks")
    fake_benchmarks.problems = lambda *args, **kwargs: [fake_problem]
    fake_pkg = types.ModuleType("trtmc_aiperf_plugins")
    fake_pkg.benchmarks = fake_benchmarks
    monkeypatch.setitem(sys.modules, "trtmc_aiperf_plugins", fake_pkg)
    monkeypatch.setitem(sys.modules, "trtmc_aiperf_plugins.benchmarks", fake_benchmarks)
    monkeypatch.setattr(absolute, "selection_environment", lambda *args, **kwargs: {})

    planned = absolute.plan(
        Environment({}),
        {"operation": "generate", "candidate": {"checkpoint": "org/model"}, "reference": {}},
        {"suite": "mmlu", "plugin": "mmlu"},
    )
    assert planned == [{"task": "mmlu_math", "gold": "A", "probe_prompt": "2 + 2 = ?", "generation_size": 8}]
    for endpoint, expected_route in (("chat", "/v1/chat/completions"), ("completions", "/v1/completions")):
        model = {"operation": "generate", "absolute": [{"suite": "mmlu", "plugin": "mmlu", "endpoint": endpoint}]}
        probes = absolute.select_compile_probes(model, {"mmlu": planned}, {"url": "http://127.0.0.1:8900"})
        assert probes[0][0] == expected_route
        assert probes[0][1]["max_tokens"] == 8


def test_compile_probe_never_echoes_server_paths_or_lengthens_or_breaks_prompt_frame():
    """P1-04: base_request fallback does not echo server-local paths, never lengthens prompts, and skips prompt_frame."""
    media_service = {
        "url": "http://127.0.0.1:8900",
        "info": {"base_request": {"image_path": "/server/only/cat.png", "prompt": "describe this image briefly"}},
    }
    probes = absolute.select_compile_probes({"operation": "generate"}, {}, media_service)
    assert len(probes) == 2
    assert "image_path" not in probes[0][1]["request"]
    assert "image_path" not in probes[1][1]["request"]
    assert len(probes[1][1]["request"]["prompt"]) < len("describe this image briefly")

    # Short prompt or prompt_frame must NOT be lengthened or corrupted; replays original as second probe.
    framed = {"operation": "generate", "prompt_frame": "Q: {prompt}\nA:"}
    framed_probes = absolute.select_compile_probes(framed, {}, media_service)
    assert len(framed_probes) == 2
    assert framed_probes[0] == framed_probes[1]

    short_service = {"url": "http://127.0.0.1:8900", "info": {"base_request": {"prompt": "hi there"}}}
    short_probes = absolute.select_compile_probes({"operation": "generate"}, {}, short_service)
    assert len(short_probes) == 2
    assert short_probes[0] == short_probes[1]


def test_compile_probe_timeout_aborts_within_budget_and_falls_back_to_eager(tmp_path, monkeypatch):
    """A quality_only model with probe_request=None whose 2nd compile sample hangs exceeds the hard compile
    probe budget, triggers forced stop, writes compile-probe.json, and automatically falls back to eager."""
    call_count = 0

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            nonlocal call_count
            call_count += 1
            length = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(length)
            if call_count == 1:
                body = json.dumps({"trtmc_timing": {"model_call_ms": 12.0, "compiled_graphs": 2, "graph_breaks": 1}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                time.sleep(5.0)
                self.send_response(200)
                self.end_headers()

    forced_stops = []
    started = []

    with _local_server(Handler) as (url, _port):
        @contextmanager
        def fake_serving_replicas(environment, model, backend, out, *, mode, precision, compile_fallback=None, **kwargs):
            started.append((mode, precision, compile_fallback))
            yield {
                "url": url,
                "urls": [url],
                "replicas": 1,
                "mode": mode,
                "out": out,
                "_force_stop": lambda: forced_stops.append(mode),
            }

        monkeypatch.setattr(absolute, "serving_replicas", fake_serving_replicas)
        monkeypatch.setattr(
            absolute,
            "run_side",
            lambda environment, service, model, item, problems, out: {
                "observations": {"greedy": {0: {"label": 1}, 1: {"label": 2}}},
                "failed": {},
            },
        )
        env = Environment({"native_replicas": 1, "compile_probe_timeout_s": 0.4})
        model = {
            "operation": "classify",
            "absolute": [{"suite": "s", "metric": "top1"}],
            "reference": {"mode": "compile", "perf_precision": "fp16", "precision": "fp32"},
        }
        plans = {
            "s": [
                {"task": "s", "gold": 1, "request": {"text": "a"}},
                {"task": "s", "gold": 2, "request": {"text": "a longer dynamic input"}},
            ]
        }
        t0 = time.monotonic()
        native = absolute.run_native(env, model, "python", plans, tmp_path, probe_request=None)
        elapsed = time.monotonic() - t0

    assert elapsed < 3.0
    assert native["mode"] == "eager"
    assert "CompileBudgetError" in native["compile_fallback"]
    assert "compile probe timed out" in native["compile_fallback"]
    assert forced_stops == ["compile"]
    assert [m for m, _, _ in started] == ["compile", "eager"]
    probe_record = json.loads((tmp_path / "absolute-native-server-compile-fp16" / "compile-probe.json").read_text())
    assert probe_record["status"] == "timeout"
    assert probe_record["samples_planned"] == 2
    assert probe_record["samples_completed"] == 1
    assert probe_record["compiled_graphs"] == 2


def test_compile_probe_enforces_hard_deadline_even_when_last_sample_finishes_over_budget(tmp_path):
    """P1-05: If cumulative elapsed time exceeds budget_s after the final sample, status MUST be timeout."""
    forced = []

    def slow_probe(service, op, req, timeout_s):
        time.sleep(0.07)
        return {"trtmc_timing": {"model_call_ms": 70.0, "compiled_graphs": 1, "graph_breaks": 0}}

    service = {"url": "http://127.0.0.1:1", "mode": "compile", "_force_stop": lambda: forced.append(True)}
    probes = [
        ("/v1/tasks/generate", {"request": {"prompt": "one"}}),
        ("/v1/tasks/generate", {"request": {"prompt": "two"}}),
    ]
    with pytest.raises(absolute.CompileBudgetError, match="exceeded budget"):
        absolute.run_compile_probe(
            Environment({"compile_probe_timeout_s": 0.11}),
            service,
            {"operation": "generate"},
            probes,
            out=tmp_path,
            task_probe=slow_probe,
        )
    assert forced == [True]
    saved = json.loads((tmp_path / "compile-probe.json").read_text())
    assert saved["status"] == "timeout"


def test_generation_native_media_model_enforces_compile_probe_and_aiperf_fail_fast(tmp_path, monkeypatch):
    """P1-01: quality_only media generation models (generation.generate_native) run compile probe and fail-fast."""
    probe_calls = []
    aiperf_calls = []

    @contextmanager
    def fake_serving(environment, model, backend, out, *, mode="eager", precision=None, compile_fallback=None, **kwargs):
        out.mkdir(parents=True, exist_ok=True)
        yield {
            "url": "http://127.0.0.1:1",
            "mode": mode,
            "backend": backend,
            "out": out,
            "records": out / "records.jsonl",
            "_force_stop": lambda: None,
        }

    def fake_run_probe(environment, service, model, probes, *, out=None, **kwargs):
        probe_calls.append((service["mode"], len(probes)))
        if service["mode"] == "compile":
            raise absolute.CompileBudgetError("probe timed out")
        return {"status": "ok"}

    def fake_run_aiperf(environment, out, arguments, *, timeout_s=7200, request_timeout_s=1800, fail_fast=None, **kwargs):
        aiperf_calls.append((request_timeout_s, fail_fast is not None))
        return SimpleNamespace(exit_code=0, raw_records=lambda: [])

    monkeypatch.setattr(generation, "serving", fake_serving)
    monkeypatch.setattr(absolute, "run_compile_probe", fake_run_probe)
    monkeypatch.setattr(runner, "run_aiperf", fake_run_aiperf)
    monkeypatch.setattr(runner, "_observations", lambda env, svc, model, suite, out: (
        aiperf_calls.append((
            absolute.compile_aiperf_kwargs(env, svc, model, out).get("request_timeout_s", 1800),
            "fail_fast" in absolute.compile_aiperf_kwargs(env, svc, model, out),
        ))
    ))
    monkeypatch.setattr(generation, "_answered", lambda out, suite: [(out / "scratch" / "r1", {"request_id": "r1"})])

    suite = SimpleNamespace(
        name="geneval",
        samples=[
            {"sample_id": "s0", "request": {"prompt": "a red apple"}, "request_sha": "sha0"},
            {"sample_id": "s1", "request": {"prompt": "a blue bicycle on a snowy mountain"}, "request_sha": "sha1"},
        ],
    )
    model = {
        "model": "stable-diffusion-v1-5",
        "operation": "generate_image",
        "reference": {"mode": "compile", "perf_precision": "fp16", "precision": "fp32"},
    }
    env = Environment({"compile_probe_timeout_s": 0.05, "compile_request_timeout_s": 0.08})
    outputs, backend, precision, mode = generation.generate_native(env, model, suite, "python", tmp_path, "geneval")
    assert mode == "eager"
    assert backend == "reference"
    assert precision == "fp16"
    assert len(outputs) == 1
    assert probe_calls == [("compile", 2)]
    assert aiperf_calls == [(1800, False)]  # eager run did not inherit compile-only kwargs


def test_collect_outputs_passes_compile_aiperf_kwargs_and_converts_fail_fast(tmp_path, monkeypatch):
    """P1-01: _collect_outputs passes compile fail-fast kwargs and raises CompileBudgetError on abort."""
    seen = {}
    forced = []

    def fake_run_aiperf(environment, out, arguments, **kwargs):
        seen.update(kwargs)
        raise aiperf_runner.FailFastError("compile reference stopped serving")

    monkeypatch.setattr(runner, "run_aiperf", fake_run_aiperf)
    req = {"prompt": "cat", "num_steps": 4, "guidance_scale": 7.5, "height": 64, "width": 64}
    suite = SimpleNamespace(
        name="geneval",
        samples=[{"sample_id": "s0", "request": req, "request_sha": "sha0"}],
        write_inputs=lambda path: path,
    )
    model = {"operation": "generate_image", "catalog_request": req}
    service = {"url": "http://127.0.0.1:1", "mode": "compile", "_force_stop": lambda: forced.append(True)}
    env = Environment({"compile_request_timeout_s": 0.25})
    with pytest.raises(absolute.CompileBudgetError, match="torch.compile aborted"):
        runner._collect_outputs(env, service, model, suite, tmp_path / "aiperf")
    assert seen["request_timeout_s"] == 0.25
    assert callable(seen["fail_fast"])
    assert forced == [True]


def test_compile_probe_records_high_graph_breaks_diagnostic(tmp_path):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(length)
            body = json.dumps({"trtmc_timing": {"model_call_ms": 25.0, "compiled_graphs": 14, "graph_breaks": 15}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    with _local_server(Handler) as (url, _port):
        service = {"url": url, "mode": "compile"}
        probes = [("/v1/tasks/generate", {"request": {"prompt": "a"}}),
                  ("/v1/tasks/generate", {"request": {"prompt": "a longer prompt"}})]
        summary = absolute.run_compile_probe(Environment({"compile_probe_timeout_s": 5.0}), service,
                                             {"operation": "generate"}, probes, out=tmp_path)
    assert summary["status"] == "ok"
    assert summary["samples_completed"] == 2
    assert summary["compiled_graphs"] == 14
    assert summary["graph_breaks"] == 15
    assert summary["high_graph_breaks"] is True
    assert "graph fragmentation" in summary["warning"]
    saved = json.loads((tmp_path / "compile-probe.json").read_text())
    assert saved["high_graph_breaks"] is True


def test_stop_reaps_detached_setsid_worker_even_after_parent_crash_and_frees_port(tmp_path):
    """P1-09: Even if parent crashes after spawning a setsid() worker holding a listening port,
    _stop(..., marker=..., port=...) reaps the worker and frees the port."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    child_pid_file = tmp_path / "child.pid"
    marker = "test-instance-marker-p109"
    worker_code = (
        "import signal, socket, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "s = socket.socket()\n"
        "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"s.bind(('127.0.0.1', {port}))\n"
        "s.listen(1)\n"
        "time.sleep(60)\n"
    )
    launcher = (
        "import subprocess, sys\n"
        f"child = subprocess.Popen([sys.executable, '-c', {worker_code!r}], start_new_session=True)\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        "sys.exit(1)\n"  # parent crashes immediately after spawning detached worker
    )
    env = {**os.environ, services.SERVER_INSTANCE_ENV: marker}
    proc = subprocess.Popen([sys.executable, "-c", launcher], env=env, start_new_session=True)
    proc.wait(timeout=5.0)
    deadline = time.monotonic() + 5.0
    while (not child_pid_file.is_file() or services._port_free(port)) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert child_pid_file.is_file()
    child_pid = int(child_pid_file.read_text().strip())
    assert services._alive(child_pid)
    assert not services._port_free(port)

    old_force = services.FORCE_STOP_S
    services.FORCE_STOP_S = 0.25
    try:
        services._stop(proc, force=True, port=port, marker=marker)
    finally:
        services.FORCE_STOP_S = old_force
    assert not services._alive(child_pid)
    assert services._port_free(port)


def test_stop_pid_reuse_guard_never_signals_reused_pid(monkeypatch):
    """P1-10: _merge_tree and _signal_tree never overwrite starttime or signal a reused PID."""
    tracked = {12345: "1000"}
    services._merge_tree(tracked, {12345: "9999", 23456: "2000"})
    assert tracked[12345] == "1000"  # original starttime preserved, not overwritten
    assert tracked[23456] == "2000"

    killed: list[tuple[str, int, int]] = []
    monkeypatch.setattr(services, "_pid_starttime", lambda pid: "9999" if pid == 12345 else "2000")
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: killed.append(("killpg", pgid, sig)))
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append(("kill", pid, sig)))

    services._signal_tree(12345, tracked, signal.SIGKILL, root_start="1000")
    # PID 12345 has starttime 9999 != 1000 -> neither killpg(12345) nor kill(12345) may fire!
    assert ("killpg", 12345, signal.SIGKILL) not in killed
    assert ("kill", 12345, signal.SIGKILL) not in killed
    assert ("kill", 23456, signal.SIGKILL) in killed


def test_compile_fail_fast_respects_scoring_contract_and_dataset_loading_and_in_flight(tmp_path):
    """P1-06 & P1-07: Valid HTTP 200 InvalidInferenceResultError, capacity 422, idle dataset loading
    (in_flight=0), and post-READY_MARKER export do NOT false-kill; in_flight stall, 503, and
    per-replica stall DO abort promptly."""
    state = {"status": 200, "reason": "", "in_flight": 0, "oldest_in_flight_s": 0.0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/health/ready":
                self.send_response(state["status"])
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if state["status"] == 200:
                    payload = {
                        "status": "ready",
                        "in_flight": state["in_flight"],
                        "oldest_in_flight_s": state["oldest_in_flight_s"],
                    }
                else:
                    payload = {"status": "unavailable", "reason": state["reason"]}
                self.wfile.write(json.dumps(payload).encode())

    with _local_server(Handler) as (url, _port):
        out = tmp_path / "run_contract"
        raw_dir = out / "raw_records"
        raw_dir.mkdir(parents=True)
        raw_file = raw_dir / "part0.jsonl"
        service = {"url": url, "urls": [url], "mode": "compile"}
        fail_fast = absolute.make_compile_fail_fast(service, out, request_timeout_s=0.2)

        # Dataset loading for 0.45s while in_flight=0 must NOT trigger stall kill even with request_timeout_s=0.2.
        time.sleep(0.45)
        assert fail_fast() is None

        # Valid wrong answer (HTTP 200 + InvalidInferenceResultError) and capacity 422 must NOT fail fast.
        cap_msg = json.dumps({"error": {"code": "backend_rejected_request", "message": "prompt exceeds the prefill profile"}})
        raw_file.write_text(
            json.dumps({"status": 200, "error": {"type": "InvalidInferenceResultError", "message": "empty"}}) + "\n"
            + json.dumps({"status": 422, "error": {"message": cap_msg}}) + "\n"
        )
        assert fail_fast() is None

        # Active in-flight request stalled beyond steady_limit (0.25s) MUST fail fast.
        state["in_flight"] = 1
        state["oldest_in_flight_s"] = 0.4
        reason = fail_fast()
        assert reason is not None and "stalled in flight" in reason

        # Reset in_flight=0, flip /health/ready to 503 -> immediate fail fast.
        state.update(status=503, reason="FailOnRecompileLimitHit", in_flight=0, oldest_in_flight_s=0.0)
        reason = fail_fast()
        assert reason is not None and "FailOnRecompileLimitHit" in reason


def test_compile_fail_fast_multi_replica_single_stalled_replica_not_masked(tmp_path):
    """P1-07: On servers without in_flight telemetry, one active replica never masks another stalled replica."""
    r0 = tmp_path / "r0.jsonl"
    r1 = tmp_path / "r1.jsonl"
    r0.write_text("")
    r1.write_text("")
    out = tmp_path / "run_multi"
    out.mkdir()
    service = {"mode": "compile", "records_paths": [r0, r1]}
    fail_fast = absolute.make_compile_fail_fast(service, out, request_timeout_s=0.2)

    # Idle before traffic -> no false kill.
    time.sleep(0.35)
    assert fail_fast() is None

    # Both replicas complete 1 request, then r0 stalls while r1 keeps advancing.
    r0.write_text('{"ok":1}\n')
    r1.write_text('{"ok":1}\n')
    assert fail_fast() is None
    time.sleep(0.15)
    r1.write_text('{"ok":1}\n{"ok":2}\n')
    assert fail_fast() is None
    time.sleep(0.2)
    r1.write_text('{"ok":1}\n{"ok":2}\n{"ok":3}\n')
    reason = fail_fast()
    assert reason is not None and "r0.jsonl" in reason


def test_aiperf_run_enforces_hard_deadline_over_slow_fail_fast_and_fast_exit(tmp_path):
    """P1-08: Slow fail_fast callback cannot overrun timeout_s; fast non-zero CLI exit does not stall 180s."""
    # Case 1: fail_fast blocks for 0.6s, run timeout_s=0.15s -> TimeoutExpired promptly, NOT success at 0.6s.
    def slow_monitor():
        time.sleep(0.6)
        return None

    with open(tmp_path / "slow.log", "w") as log:
        t0 = time.monotonic()
        with pytest.raises(subprocess.TimeoutExpired):
            aiperf_runner._run(
                [sys.executable, "-c", "import time; time.sleep(0.3)"],
                log,
                {},
                timeout_s=0.15,
                fail_fast=slow_monitor,
                poll_interval_s=0.05,
            )
        assert time.monotonic() - t0 < 0.45

    # Case 2: CLI exits immediately with code 2 and no READY_MARKER -> run_aiperf returns promptly (<3s, not 180s).
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    out = tmp_path / "cli_fail"
    t0 = time.monotonic()
    run = aiperf_runner.run_aiperf(
        env,
        out,
        [],
        command_prefix=[sys.executable, "-c", "import sys; sys.exit(2)"],
        timeout_s=30.0,
    )
    assert run.exit_code == 2
    assert time.monotonic() - t0 < 3.0


def test_aborted_compile_batch_records_partial_evidence_and_run_key_tracks_compile_budgets(tmp_path):
    """P1-11: Partial raw rows from a FailFastError batch enter execution.jsonl so first_native supersedes them;
    changing compile budgets changes campaign.run_key() for compile models."""
    out = tmp_path / "session"
    out.mkdir()
    (out / "execution.jsonl").write_text("")
    sess = execution.Session(out, {}, lambda: 0.0, lambda obs: obs, lambda a, b: True)

    env = Environment({"hf_datasets_cache": str(tmp_path / "cache")})
    run_dir = out / "partial_aiperf"
    script = (
        "import json, pathlib, sys, time\n"
        f"raw_dir = pathlib.Path({str(run_dir)!r}) / 'raw_records'\n"
        "raw_dir.mkdir(parents=True, exist_ok=True)\n"
        "rec = {'status': 200, 'metadata': {'benchmark_phase': 'profiling', 'conversation_id': '0'}, "
        "'payload': {'request': {'prompt': 'hi'}}, "
        "'responses': [{'text': json.dumps({'trtmc_timing': {'model_call_ms': 10.0}, 'trtmc_observation': {'text': 'ok'}})}]}\n"
        "(raw_dir / 'part0.jsonl').write_text(json.dumps(rec) + '\\n')\n"
        "time.sleep(10)\n"
    )
    calls = {"n": 0}

    def trip_after_write():
        calls["n"] += 1
        return "compile reference stopped serving" if (run_dir / "raw_records" / "part0.jsonl").is_file() else None

    with execution.session(sess), execution.service({"side": "reference", "mode": "compile"}), execution.workload("w", "both"):
        start_cp = execution.checkpoint()
        with pytest.raises(aiperf_runner.FailFastError):
            aiperf_runner.run_aiperf(
                env,
                run_dir,
                [],
                command_prefix=[sys.executable, "-c", script],
                timeout_s=10.0,
                fail_fast=trip_after_write,
                poll_interval_s=0.05,
            )
        execution.supersede(start_cp)

    loaded = execution.read_batches(out / "execution.jsonl")
    assert len(loaded) == 1
    assert loaded[0]["superseded"] is True
    assert len(loaded[0]["records"]) == 1

    # Changing compile budgets must invalidate run_key for compile models.
    model = {"model": "demo", "operation": "generate", "reference": {"mode": "compile"}}
    e1 = Environment({"serve_python": sys.executable, "compile_probe_timeout_s": 1.0, "compile_request_timeout_s": 1.0})
    e2 = Environment({"serve_python": sys.executable, "compile_probe_timeout_s": 600.0, "compile_request_timeout_s": 300.0})
    assert campaign.run_key(e1, model) != campaign.run_key(e2, model)


def test_settle_and_compile_timeouts_are_bounded_and_validated():
    env = Environment({})
    model = {"catalog_profile": "demo"}
    assert absolute.run_timeout(env, model) == 12 * 3600
    assert absolute.settle_timeout(env, model, mode="eager") == 12 * 3600
    assert absolute.settle_timeout(env, model, mode="compile") == absolute.COMPILE_REQUEST_TIMEOUT_S == 300.0
    assert absolute.compile_probe_budget(env, model) == absolute.COMPILE_PROBE_BUDGET_S == 600.0

    long_env = Environment({"deadlines": {"demo": 1200}})
    assert absolute.settle_timeout(long_env, model, mode="eager") == 1200.0
    assert absolute.settle_timeout(long_env, model, mode="compile") == 300.0

    very_long_env = Environment({"deadlines": {"demo": 3600}})
    assert absolute.settle_timeout(very_long_env, model, mode="eager") == 3600.0
    assert absolute.settle_timeout(very_long_env, model, mode="compile") == 300.0

    short_env = Environment({"deadlines": {"demo": 90}})
    assert absolute.settle_timeout(short_env, model, mode="eager") == 90.0
    assert absolute.compile_probe_budget(short_env, model) == 90.0
    assert absolute.compile_request_timeout(short_env, model) == 90.0

    for bad in (0, -5, True, float("nan"), float("inf")):
        with pytest.raises(ConfigError):
            absolute.compile_probe_budget(Environment({"compile_probe_timeout_s": bad}), model)
        with pytest.raises(ConfigError):
            absolute.compile_request_timeout(Environment({"compile_request_timeout_s": bad}), model)


def test_cancel_wait_for_enforces_timeout_deadline():
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="timed out after"):
        cancel.wait_for(lambda: time.sleep(10), timeout_s=0.2)
    assert time.monotonic() - t0 < 2.0


def test_time_reference_compile_probe_timeout_triggers_eager_fallback(tmp_path, monkeypatch):
    """Fixed-request _reference_perf also enforces the 2-sample compile probe budget and falls back to eager."""
    started = []
    forced = []

    @contextmanager
    def fake_serving(environment, model, backend, out, *, mode="eager", precision=None, compile_fallback=None, **kwargs):
        started.append((mode, compile_fallback))
        yield {
            "url": "http://127.0.0.1:1",
            "info": {"backend": backend, "timing_scope": "task-call-wall"},
            "mode": mode,
            "out": out,
            "_force_stop": lambda: forced.append(mode),
        }

    def fake_probe(service, operation, request, timeout_s=3600):
        if service.get("mode") == "compile":
            raise TimeoutError("compile hung")
        return {}

    monkeypatch.setattr(runner, "serving", fake_serving)
    monkeypatch.setattr(runner, "probe", fake_probe)
    monkeypatch.setattr(
        runner,
        "_perf_run",
        lambda *args: (SimpleNamespace(raw_records=lambda: []), {"p50_ms": 5.0, "ci_percent": 0.5, "per_run_p50_ms": [5.0]}),
    )
    suite = SimpleNamespace(name="catalog", samples=[{"request": {"prompt": "Hello world"}}])
    model = {
        "model": "m",
        "operation": "generate",
        "candidate": {"max_sequence_length": 256},
        "reference": {"mode": "compile", "perf_precision": "fp16", "precision": "fp32"},
    }
    policy = {
        "reference_modes": ["compile"],
        "measurement": {},
        "aggregation": {"compile": "mean", "eager": "mean"},
    }
    timed = runner._reference_perf(Environment({"compile_probe_timeout_s": 5.0}), model, policy, [suite],
                                   "python", runner._Phases(tmp_path), tmp_path)
    stats = timed["compile"]["catalog"][1]
    assert stats["mode"] == "eager"
    assert "CompileBudgetError" in stats["compile_fallback"]
    assert forced == ["compile"]
    assert [m for m, _ in started] == ["compile", "eager"]


def test_consecutive_short_requests_do_not_false_trigger_in_flight_stall(tmp_path):
    """P1-A: Continuous healthy short requests (in_flight=1, oldest_in_flight_s < limit) must not trigger stall."""
    state = {"in_flight": 1, "oldest_in_flight_s": 0.05}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/health/ready":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ready", **state}).encode())

    with _local_server(Handler) as (url, _port):
        out = tmp_path / "healthy_stream"
        out.mkdir()
        fail_fast = absolute.make_compile_fail_fast({"url": url, "urls": [url], "mode": "compile"},
                                                    out, request_timeout_s=0.2)
        for _ in range(8):
            assert fail_fast() is None
            time.sleep(0.06)  # total wall time ~0.48s > steady_limit (0.25s), yet each request is only 0.05s


def test_timed_out_probe_does_not_hit_reused_port_and_selection_counts_in_budget(tmp_path, monkeypatch):
    """P1-B: A probe whose serialization exceeds budget never sends HTTP after timeout; selection time is budgeted."""
    eager_hits: list[str] = []

    class EagerHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(length)
            eager_hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

    real_dumps = json.dumps

    def slow_dumps(obj, *args, **kwargs):
        if isinstance(obj, dict) and obj.get("slow_probe"):
            time.sleep(0.25)
        return real_dumps(obj, *args, **kwargs)

    with _local_server(EagerHandler) as (url, _port):
        monkeypatch.setattr(absolute.json, "dumps", slow_dumps)
        with pytest.raises(TimeoutError):
            absolute._probe_http(f"{url}/v1/tasks/generate", {"slow_probe": True}, timeout_s=0.06)
        time.sleep(0.3)
    assert eager_hits == []

    # Probe selection time exceeding budget triggers CompileBudgetError and records timeout.
    forced: list[bool] = []
    service = {"url": "http://127.0.0.1:1", "mode": "compile", "_force_stop": lambda: forced.append(True)}
    env = Environment({"compile_probe_timeout_s": 0.08})

    def slow_select():
        time.sleep(0.16)
        return [("/v1/tasks/generate", {"request": {"prompt": "hi"}})]

    with pytest.raises(absolute.CompileBudgetError, match="selection timed out"):
        absolute._prepare_and_run_compile_probe(env, service, {"operation": "generate"}, slow_select, out=tmp_path)
    assert forced == [True]
    record = json.loads((tmp_path / "compile-probe.json").read_text())
    assert record["status"] == "timeout"
    assert record["elapsed_s"] >= 0.08


def test_deadline_enforced_over_final_callback_and_missing_ready_marker(tmp_path):
    """P1-C: Total deadline is enforced when final fail_fast overruns or READY_MARKER never appears."""
    with open(tmp_path / "overrun.log", "w") as log:
        def heavy_check():
            time.sleep(0.15)
            return None

        with pytest.raises(subprocess.TimeoutExpired):
            aiperf_runner._run(
                [sys.executable, "-c", "pass"],
                log,
                {},
                timeout_s=0.08,
                fail_fast=heavy_check,
                poll_interval_s=0.05,
            )

    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    out = tmp_path / "no_ready_marker"
    with pytest.raises(subprocess.TimeoutExpired):
        aiperf_runner.run_aiperf(
            env,
            out,
            [],
            command_prefix=[sys.executable, "-c", "pass"],
            timeout_s=0.18,
        )


def test_health_check_aborts_on_tcp_resets_and_slow_503_drip(tmp_path):
    """P1-D: Repeated TCP resets trigger unresponsive abort; slow 503 body drip aborts immediately."""
    # Case 1: TCP reset server (immediately close socket without response).
    sock_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock_srv.bind(("127.0.0.1", 0))
    reset_port = sock_srv.getsockname()[1]
    sock_srv.listen(32)
    stop_reset = threading.Event()

    def accept_and_reset():
        sock_srv.settimeout(0.1)
        while not stop_reset.is_set():
            try:
                conn, _ = sock_srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.recv(1024)
            except OSError:
                pass
            conn.close()

    t_reset = threading.Thread(target=accept_and_reset, daemon=True)
    t_reset.start()
    try:
        out = tmp_path / "reset_run"
        out.mkdir()
        ff = absolute.make_compile_fail_fast({"url": f"http://127.0.0.1:{reset_port}", "mode": "compile"},
                                             out, request_timeout_s=0.15)
        reason = None
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            reason = ff()
            if reason is not None:
                break
            time.sleep(0.03)
        assert reason is not None and "unresponsive" in reason
    finally:
        stop_reset.set()
        sock_srv.close()
        t_reset.join(timeout=1.0)

    # Case 2: Slow 503 body drip (1 byte every 30ms for 1.2s) -> aborts within 0.3s.
    drip_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    drip_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    drip_srv.bind(("127.0.0.1", 0))
    drip_port = drip_srv.getsockname()[1]
    drip_srv.listen(8)
    stop_drip = threading.Event()

    def accept_and_drip():
        drip_srv.settimeout(0.1)
        while not stop_drip.is_set():
            try:
                conn, _ = drip_srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.recv(1024)
                body = b'{"status":"unavailable","reason":"slow_drip"}'
                conn.sendall(f"HTTP/1.1 503 Service Unavailable\r\nContent-Length: {len(body)}\r\n\r\n".encode())
                for b in body:
                    if stop_drip.is_set():
                        break
                    conn.sendall(bytes([b]))
                    time.sleep(0.03)
            except OSError:
                pass
            finally:
                conn.close()

    t_drip = threading.Thread(target=accept_and_drip, daemon=True)
    t_drip.start()
    try:
        out2 = tmp_path / "drip_run"
        out2.mkdir()
        ff2 = absolute.make_compile_fail_fast({"url": f"http://127.0.0.1:{drip_port}", "mode": "compile"},
                                              out2, request_timeout_s=0.4)
        t0 = time.monotonic()
        reason2 = ff2()
        elapsed = time.monotonic() - t0
        assert reason2 is not None and "stopped serving" in reason2
        assert elapsed < 0.35
    finally:
        stop_drip.set()
        drip_srv.close()
        t_drip.join(timeout=1.5)


def test_select_compile_probes_completions_dedup_and_mixed_metric_plugin():
    """P1-E: Completions dedups on actual prompt (ignoring probe_messages); mixed metric+plugin yields 2 probes."""
    service = {"url": "http://127.0.0.1:8900"}
    comp_model = {"operation": "generate", "absolute": [{"suite": "bench", "endpoint": "completions"}]}
    plans = {
        "bench": [
            {"probe_prompt": "x", "probe_messages": [{"role": "user", "content": "msg a"}]},
            {"probe_prompt": "x", "probe_messages": [{"role": "user", "content": "message b longer"}]},
            {"probe_prompt": "longer prompt here", "probe_messages": [{"role": "user", "content": "c"}]},
        ]
    }
    probes = absolute.select_compile_probes(comp_model, plans, service)
    assert len(probes) == 2
    assert [p[1]["prompt"] for p in probes] == ["x", "longer prompt here"]

    mixed_model = {
        "operation": "generate",
        "absolute": [
            {"suite": "metric_s"},
            {"suite": "plugin_s", "endpoint": "chat"},
        ],
    }
    mixed_plans = {
        "metric_s": [{"request": {"prompt": "metric one"}}],
        "plugin_s": [{"probe_messages": [{"role": "user", "content": "plugin one"}]}],
    }
    mixed_probes = absolute.select_compile_probes(mixed_model, mixed_plans, service)
    assert len(mixed_probes) == 2
    assert mixed_probes[0][0] == "/v1/tasks/generate"
    assert mixed_probes[1][0] == "/v1/chat/completions"


def test_client_orphan_setsid_worker_reaped_on_nonzero_exit_and_cancel(tmp_path):
    """P1-F: Detached setsid() client worker is reaped on CLI exit code 2 and on cancel during _wait_ready."""
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    worker_pid_file = tmp_path / "worker.pid"
    spawn_and_exit2 = (
        "import os, subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
        f"open({str(worker_pid_file)!r}, 'w').write(str(p.pid)); "
        "sys.exit(2)"
    )
    run = aiperf_runner.run_aiperf(
        env, tmp_path / "exit2", [],
        command_prefix=[sys.executable, "-c", spawn_and_exit2],
        timeout_s=10.0,
    )
    assert run.exit_code == 2
    worker_pid = int(worker_pid_file.read_text().strip())
    assert services._pid_starttime(worker_pid) is None

    # Cancel during _wait_ready still reaps detached worker.
    worker_pid_file2 = tmp_path / "worker2.pid"
    spawn_and_exit0 = (
        "import os, subprocess, sys; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
        f"open({str(worker_pid_file2)!r}, 'w').write(str(p.pid)); "
        "sys.exit(0)"
    )
    timer = threading.Timer(0.2, cancel.EVENT.set)
    timer.start()
    try:
        with pytest.raises(cancel.Cancelled):
            aiperf_runner.run_aiperf(
                env, tmp_path / "cancel_wait", [],
                command_prefix=[sys.executable, "-c", spawn_and_exit0],
                timeout_s=10.0,
            )
    finally:
        timer.cancel()
        cancel.EVENT.clear()
    worker_pid2 = int(worker_pid_file2.read_text().strip())
    assert services._pid_starttime(worker_pid2) is None


def test_unkillable_survivor_raises_gpu_state_error_and_blocks_eager(monkeypatch):
    """P1-G: When SIGKILL cannot terminate a detached worker, _stop raises GpuStateError and first_native aborts."""
    marker = "test-unkillable-worker"
    worker = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        env={**os.environ, services.SERVER_INSTANCE_ENV: marker},
        start_new_session=True,
    )
    parent = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    parent.wait()
    real_kill = os.kill
    try:
        def deny_worker(pid, sig):
            if pid == worker.pid:
                raise PermissionError("simulated EPERM")
            return real_kill(pid, sig)

        monkeypatch.setattr(services.os, "kill", deny_worker)
        monkeypatch.setattr(services, "FORCE_STOP_S", 0.05)

        attempts: list[str] = []

        def run_attempt(att):
            attempts.append(att.mode)
            if att.mode == "compile":
                services._stop(parent, force=True, marker=marker, root_start=None)
            return "ok"

        with pytest.raises(services.GpuStateError, match="refusing to continue"):
            runner.first_native({"mode": "compile", "perf_precision": "fp16", "precision": "fp32"}, run_attempt)
        assert attempts == ["compile"]  # eager MUST NOT start while worker survives
    finally:
        monkeypatch.undo()
        try:
            os.kill(worker.pid, signal.SIGKILL)
        except OSError:
            pass
        worker.wait()


def test_missing_root_start_never_adopts_reused_pid(monkeypatch):
    """P1-H: When root_start is None and the original process already exited, a reused PID is never signalled."""
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    killed: list[tuple[str, int]] = []
    try:
        fake_reaped = SimpleNamespace(pid=unrelated.pid, poll=lambda: 0, wait=lambda *a, **kw: 0)
        monkeypatch.setattr(services.os, "kill", lambda pid, sig: killed.append(("kill", pid)))
        monkeypatch.setattr(services.os, "killpg", lambda pgid, sig: killed.append(("killpg", pgid)))
        services._stop(fake_reaped, force=True, marker="different-marker", root_start=None)
        services._stop(fake_reaped, force=False, marker=None, root_start=None)
        aiperf_runner._reap_client_tree(unrelated.pid, marker="different-marker", root_start=None)
        assert killed == []
        assert unrelated.poll() is None
    finally:
        monkeypatch.undo()
        unrelated.kill()
        unrelated.wait()


def test_aborted_evidence_merges_shards_tolerates_truncated_inputs_and_cancel(tmp_path):
    """P1-I: Aborted runs combine empty/partial merged export with shards, tolerate torn inputs.json, and record cancel."""
    run_dir = tmp_path / "aborted"
    (run_dir / "raw_records").mkdir(parents=True)
    row1 = {"status": 200, "metadata": {"benchmark_phase": "profiling", "x_request_id": "r1"}, "payload": {"a": 1},
            "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 10.0}})}]}
    row2 = {"status": 200, "metadata": {"benchmark_phase": "profiling", "x_request_id": "r2"}, "payload": {"a": 2},
            "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 12.0}})}]}
    (run_dir / "raw_records" / "part0.jsonl").write_text(json.dumps(row1) + "\n" + json.dumps(row2) + "\n")
    # Empty merged file + truncated inputs.json
    (run_dir / aiperf_runner.RAW_EXPORT).write_text("")
    (run_dir / "inputs.json").write_text('{"data": [{"session_id": "s0"')
    aborted = aiperf_runner.AiperfRun(run_dir, -1, [])
    assert len(aborted.raw_records()) == 2
    assert aborted.conversation_indices() == {}

    # Partial merged file (row1 + torn line) + shard (row1 + row2) -> deduplicated 2 rows.
    (run_dir / aiperf_runner.RAW_EXPORT).write_text(json.dumps(row1) + "\n" + '{"status": 200, "truncated')
    assert len(aborted.raw_records()) == 2

    # Cancelled run records partial batch into execution ledger.
    out = tmp_path / "cancel_ledger"
    out.mkdir()
    sess = execution.Session(out, {}, lambda: 0.0, lambda obs: obs, lambda a, b: a == b, smoke=True)
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    cancel_run_dir = out / "run_cancel"
    script = (
        f"import pathlib, time; "
        f"d = pathlib.Path({str(cancel_run_dir)!r}) / 'raw_records'; d.mkdir(parents=True, exist_ok=True); "
        f"(d / 'p0.jsonl').write_text({(json.dumps(row1) + chr(10))!r}); "
        f"time.sleep(30)"
    )
    timer = threading.Timer(0.5, cancel.EVENT.set)
    timer.start()
    try:
        with execution.session(sess), execution.service({"side": "reference", "mode": "compile"}), execution.workload("w", "both"):
            with pytest.raises(cancel.Cancelled):
                aiperf_runner.run_aiperf(
                    env, cancel_run_dir, [],
                    command_prefix=[sys.executable, "-c", script],
                    timeout_s=10.0,
                )
    finally:
        timer.cancel()
        cancel.EVENT.clear()
    batches = execution.read_batches(out / "execution.jsonl")
    assert len(batches) == 1
    assert len(batches[0]["records"]) == 1


def test_superseded_torn_compile_shard_does_not_break_reuse_of_valid_eager_generation(tmp_path):
    """P1-J: generate_native(reuse=True) checks execution.can_reuse() first and skips torn superseded compile dir."""
    suite = SimpleNamespace(
        name="geneval",
        samples=[{"sample_id": "s0", "request": {"prompt": "hello"}, "request_sha": absolute.request_sha({"prompt": "hello"})}],
    )
    model = {
        "model": "sd",
        "operation": "generate_image",
        "reference": {"mode": "compile", "perf_precision": "fp16", "precision": "fp32"},
    }
    compile_dir = tmp_path / "geneval-native-reference-compile-fp16"
    eager_dir = tmp_path / "geneval-native-reference-fp16"
    inputs_text = json.dumps({"text": json.dumps({"request": {"prompt": "hello"}})}) + "\n"

    # Superseded compile dir with torn JSON in raw_records and records.jsonl.
    (compile_dir / "aiperf" / "raw_records").mkdir(parents=True)
    (compile_dir / "aiperf.inputs.jsonl").write_text(inputs_text)
    (compile_dir / "records.jsonl").write_text('{"request_id": "bad"\n{"torn')
    (compile_dir / "aiperf" / "raw_records" / "p0.jsonl").write_text('{"status": 200, "torn')

    # Valid complete eager dir.
    (eager_dir / "aiperf").mkdir(parents=True)
    (eager_dir / "scratch" / "req1").mkdir(parents=True)
    (eager_dir / "aiperf.inputs.jsonl").write_text(inputs_text)
    (eager_dir / "records.jsonl").write_text(
        json.dumps({"request_id": "req1", "route": "/v1/tasks/generate_image", "observation": {"ok": True}}) + "\n"
    )
    (eager_dir / "aiperf" / "inputs.json").write_text(json.dumps({"data": [{"session_id": "c0"}]}))
    (eager_dir / "aiperf" / aiperf_runner.RAW_EXPORT).write_text(
        json.dumps({
            "status": 200,
            "metadata": {"benchmark_phase": "profiling", "x_request_id": "req1", "conversation_id": "c0"},
            "payload": {"request": {"prompt": "hello"}},
            "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 5.0}})}],
        }) + "\n"
    )

    sess = execution.Session(tmp_path, {}, lambda: 0.0, lambda obs: obs, lambda a, b: a == b, smoke=True)
    sess.batches = [
        {"batch_id": "b1", "superseded": True, "records": [{"output_ref": {"aiperf_run": str(compile_dir / "aiperf")}}]},
        {"batch_id": "b2", "superseded": False, "records": [{"output_ref": {"aiperf_run": str(eager_dir / "aiperf")}}]},
    ]
    with execution.session(sess):
        outputs, backend, precision, mode = generation.generate_native(
            Environment({}), model, suite, sys.executable, tmp_path, "geneval", reuse=True,
        )
    assert (backend, precision, mode) == ("reference", "fp16", "eager")
    assert len(outputs) == 1
    assert outputs[0][0] == eager_dir / "scratch" / "req1"


def test_pass4_denied_sigint_and_sigkill_raise_gpu_state_error_and_block_eager(monkeypatch):
    """Pass 3 #1 & #3: Denied SIGINT/SIGKILL never leaks PermissionError into eager or waits unboundedly."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(10)"],
        start_new_session=True,
    )
    attempts: list[str] = []
    try:
        monkeypatch.setattr(services, "STOP_S", 0.05)
        monkeypatch.setattr(services, "FORCE_STOP_S", 0.05)
        monkeypatch.setattr(services, "PORT_FREE_WAIT_S", 0.05)

        def deny_killpg(pgid, sig):
            if pgid == proc.pid:
                raise PermissionError("denied")
            return orig_killpg(pgid, sig)

        def deny_kill(pid, sig):
            if pid == proc.pid:
                raise PermissionError("denied")
            return orig_kill(pid, sig)

        orig_killpg = os.killpg
        orig_kill = os.kill
        monkeypatch.setattr(services.os, "killpg", deny_killpg)
        monkeypatch.setattr(services.os, "kill", deny_kill)

        t0 = time.monotonic()
        def run_attempt(attempt):
            attempts.append(attempt.mode)
            services._stop(proc, force=False)

        with pytest.raises(services.GpuStateError, match="failed to stop server process"):
            runner.first_native({"mode": "compile", "perf_precision": "fp16", "precision": "fp32"}, run_attempt)
        assert time.monotonic() - t0 < 1.5
        assert attempts == ["compile"]
    finally:
        monkeypatch.undo()
        proc.kill()
        proc.wait()


def test_pass4_env_stripped_detached_client_and_unkillable_client_survivor(tmp_path, monkeypatch):
    """Pass 3 #2: Env-stripped setsid() worker is reaped on fail-fast; unkillable client survivor blocks eager."""
    pid_file = tmp_path / "worker.pid"
    cli_script = (
        "import os, pathlib, subprocess, sys, time; "
        f"w = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "start_new_session=True, env={}); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(w.pid)); "
        "time.sleep(60)"
    )
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    with pytest.raises(aiperf_runner.FailFastError, match="boom"):
        aiperf_runner.run_aiperf(
            env,
            tmp_path / "run_env_stripped",
            [],
            command_prefix=[sys.executable, "-c", cli_script],
            timeout_s=5.0,
            fail_fast=lambda: "boom" if pid_file.is_file() else None,
            poll_interval_s=0.05,
        )
    worker_pid = int(pid_file.read_text().strip())
    assert services._pid_starttime(worker_pid) is None

    # Now deny SIGKILL on a detached client worker -> GpuStateError MUST block eager fallback!
    pid_file2 = tmp_path / "worker2.pid"
    cli_script2 = (
        "import pathlib, subprocess, sys, time; "
        "w = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
        f"pathlib.Path({str(pid_file2)!r}).write_text(str(w.pid)); "
        "time.sleep(60)"
    )
    orig_kill = os.kill
    orig_killpg = os.killpg
    attempts: list[str] = []
    worker2_pid: int | None = None
    try:
        monkeypatch.setattr(services, "FORCE_STOP_S", 0.05)

        def deny_worker_kill(pid, sig):
            if pid_file2.is_file() and pid == int(pid_file2.read_text().strip()):
                raise PermissionError("denied")
            return orig_kill(pid, sig)

        def deny_worker_killpg(pgid, sig):
            if pid_file2.is_file() and pgid == int(pid_file2.read_text().strip()):
                raise PermissionError("denied")
            return orig_killpg(pgid, sig)

        monkeypatch.setattr(services.os, "kill", deny_worker_kill)
        monkeypatch.setattr(services.os, "killpg", deny_worker_killpg)

        def run_attempt(attempt):
            attempts.append(attempt.mode)
            aiperf_runner.run_aiperf(
                env,
                tmp_path / f"run_surv_{attempt.mode}",
                [],
                command_prefix=[sys.executable, "-c", cli_script2],
                timeout_s=5.0,
                fail_fast=lambda: "boom" if pid_file2.is_file() else None,
                poll_interval_s=0.05,
            )

        with pytest.raises(services.GpuStateError, match="failed to stop AIPerf client process"):
            runner.first_native({"mode": "compile", "perf_precision": "fp16", "precision": "fp32"}, run_attempt)
        assert attempts == ["compile"]
        worker2_pid = int(pid_file2.read_text().strip())
    finally:
        monkeypatch.undo()
        if worker2_pid is not None:
            try:
                os.kill(worker2_pid, signal.SIGKILL)
            except OSError:
                pass


def test_pass4_missing_initial_root_start_kills_unreaped_client_promptly(tmp_path, monkeypatch):
    """Pass 3 #3: Initial _pid_starttime returning None still kills the unreaped client on timeout."""
    orig_start = services._pid_starttime
    calls = {"n": 0}

    def miss_first(pid):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return orig_start(pid)

    monkeypatch.setattr(services, "_pid_starttime", miss_first)
    t0 = time.monotonic()
    with open(tmp_path / "run.log", "w") as log:
        with pytest.raises(subprocess.TimeoutExpired):
            aiperf_runner._run(
                [sys.executable, "-c", "import time; time.sleep(3.0)"],
                log,
                {},
                timeout_s=0.15,
                poll_interval_s=0.05,
            )
    assert time.monotonic() - t0 < 0.7


def test_pass4_slow_503_with_connection_close_never_lost_or_stalled():
    """Pass 3 #5: HTTP 503 with Connection: close and stalled body latches 503 within ~100ms in both health checks."""
    def handle_conn(conn):
        try:
            conn.settimeout(1.0)
            conn.recv(4096)
            conn.sendall(
                b"HTTP/1.1 503 Service Unavailable\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: 48\r\n"
                b"Connection: close\r\n\r\n{"
            )
            time.sleep(0.8)
        except OSError:
            pass
        finally:
            conn.close()

    def serve_slow_503(sock):
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    threading.Thread(target=serve_slow_503, args=(srv,), daemon=True).start()
    try:
        url = f"http://127.0.0.1:{port}"
        t0 = time.monotonic()
        status, _ = absolute._probe_health_ready(url, timeout_s=0.2)
        elapsed_probe = time.monotonic() - t0
        assert status == 503
        assert elapsed_probe < 0.15

        t1 = time.monotonic()
        reason = services._stopped_serving(url)
        elapsed_final = time.monotonic() - t1
        assert reason == "unavailable"
        assert elapsed_final < 0.15
    finally:
        srv.close()


def test_pass4_late_probe_blocked_even_after_putheader_delay(monkeypatch):
    """Pass 3 #6: Delay inside HTTPConnection.putheader cannot transmit bytes to a rebound server after timeout."""
    import http.client

    entered = threading.Event()
    release = threading.Event()
    orig_putheader = http.client.HTTPConnection.putheader

    def delayed_putheader(self, header, *values):
        if str(header).lower() == "x-trtmc-server-instance":
            entered.set()
            release.wait(2.0)
        return orig_putheader(self, header, *values)

    monkeypatch.setattr(http.client.HTTPConnection, "putheader", delayed_putheader)
    received: list[bytes] = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]

    def accept_eager():
        srv.settimeout(0.5)
        try:
            conn, _ = srv.accept()
            received.append(conn.recv(4096))
            conn.close()
        except OSError:
            pass

    try:
        with pytest.raises(TimeoutError):
            absolute._probe_http(
                f"http://127.0.0.1:{port}/v1/tasks/classify",
                {"request": {"text": "x"}},
                timeout_s=0.08,
                headers={"X-TRTMC-Server-Instance": "old-compile-id"},
            )
        assert entered.is_set()
        listener = threading.Thread(target=accept_eager, daemon=True)
        listener.start()
        release.set()
        listener.join(1.0)
        assert received == []
    finally:
        release.set()
        srv.close()


def test_pass4_positive_exit_code_salvages_shards_and_truncated_inputs(tmp_path):
    """Pass 3 #7: Positive CLI exit (e.g. exit 2) merges shards with partial merged export and tolerates torn inputs.json."""
    run_dir = tmp_path / "exit2"
    (run_dir / "raw_records").mkdir(parents=True)
    r1 = {"status": 200, "metadata": {"benchmark_phase": "profiling", "x_request_id": "a"},
          "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 5.0}})}]}
    r2 = {"status": 200, "metadata": {"benchmark_phase": "profiling", "x_request_id": "b"},
          "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 6.0}})}]}
    (run_dir / aiperf_runner.RAW_EXPORT).write_text(json.dumps(r1) + "\n")
    (run_dir / "raw_records" / "p0.jsonl").write_text(json.dumps(r1) + "\n" + json.dumps(r2) + "\n")
    (run_dir / "inputs.json").write_text('{"data": [{"session_id": "s0"')

    run = aiperf_runner.AiperfRun(run_dir, 2, [])
    assert len(run.raw_records()) == 2
    assert run.conversation_indices() == {}


def test_pass4_async_exporter_failed_warmup_detected_after_wait_ready(tmp_path):
    """Pass 3 #8: Final fail_fast runs AFTER async export settles and catches a failed warmup row."""
    run_dir = tmp_path / "async_fail"
    exporter = (
        f"import json, pathlib, time; time.sleep(0.2); d = pathlib.Path({str(run_dir)!r}); "
        "rows = ["
        "  {'status': 500, 'metadata': {'benchmark_phase': 'warmup', 'x_request_id': 'w0'}, 'error': 'boom'},"
        "  {'status': 200, 'metadata': {'benchmark_phase': 'profiling', 'x_request_id': 'p0'}, 'responses': []},"
        "  {'status': 200, 'metadata': {'benchmark_phase': 'profiling', 'x_request_id': 'p1'}, 'responses': []},"
        "]; "
        f"(d / {aiperf_runner.RAW_EXPORT!r}).write_text('\\n'.join(json.dumps(r) for r in rows) + '\\n'); "
        f"(d / {aiperf_runner.READY_MARKER!r}).write_text('{{}}')"
    )
    cli = (
        f"import subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {exporter!r}], start_new_session=True)"
    )
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    monitor = absolute.make_compile_fail_fast({"urls": [], "pids": []}, run_dir, request_timeout_s=5.0)
    with pytest.raises(aiperf_runner.FailFastError, match="status=500"):
        aiperf_runner.run_aiperf(
            env,
            run_dir,
            [],
            command_prefix=[sys.executable, "-c", cli],
            timeout_s=5.0,
            fail_fast=monitor,
            poll_interval_s=0.05,
        )


def test_pass4_paused_async_exporter_not_killed_early_and_incomplete_export_salvaged(tmp_path):
    """Pass 3 #9: Separate-session exporter paused 0.7s under a 2.5s budget completes both rows cleanly."""
    run_dir = tmp_path / "paused_exporter"
    sentinel = tmp_path / "exporter_done"
    r1 = {"status": 200, "metadata": {"benchmark_phase": "profiling", "x_request_id": "p1"}, "responses": []}
    r2 = {"status": 200, "metadata": {"benchmark_phase": "profiling", "x_request_id": "p2"}, "responses": []}
    exporter = (
        f"import json, pathlib, time; d = pathlib.Path({str(run_dir)!r}); "
        "(d / 'raw_records').mkdir(parents=True, exist_ok=True); "
        f"(d / 'raw_records' / 's0.jsonl').write_text({(json.dumps(r1) + chr(10) + json.dumps(r2) + chr(10))!r}); "
        f"(d / {aiperf_runner.RAW_EXPORT!r}).write_text({(json.dumps(r1) + chr(10))!r}); "
        f"(d / {aiperf_runner.READY_MARKER!r}).write_text('{{}}'); "
        "time.sleep(0.7); "
        f"open(d / {aiperf_runner.RAW_EXPORT!r}, 'a').write({(json.dumps(r2) + chr(10))!r}); "
        f"pathlib.Path({str(sentinel)!r}).write_text('done')"
    )
    cli = (
        f"import subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {exporter!r}], start_new_session=True)"
    )
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    run = aiperf_runner.run_aiperf(
        env,
        run_dir,
        [],
        command_prefix=[sys.executable, "-c", cli],
        timeout_s=2.5,
    )
    assert run.exit_code == 0
    assert sentinel.is_file()
    assert len(run.raw_records()) == 2


def test_pass4_large_candidate_probe_selection_and_dedup_and_rerank_size():
    """Pass 3 #4 & nonblocking: 64 MiB candidate stays fast, identical completions are not duplicated, rerank sizes include documents."""
    big = "a" * (64 * 1024 * 1024)
    t0 = time.monotonic()
    picked = absolute._pick_two_probes(
        [("/v1/tasks/classify", {"request": {"blob": big}}), ("/v1/tasks/classify", {"request": {"blob": "small"}})],
        prefer_shortest_first=True,
    )
    assert time.monotonic() - t0 < 0.05
    assert len(picked) == 2

    # Identical completions must not duplicate.
    dup = absolute._pick_two_probes(
        [("/v1/completions", {"model": "trtmc", "prompt": "same", "max_tokens": 16}),
         ("/v1/completions", {"model": "trtmc", "prompt": "same", "max_tokens": 16})],
        prefer_shortest_first=True,
    )
    assert len(dup) == 1

    # Reranking request size includes document lengths.
    s_short = absolute._request_size({"query": "same", "documents": ["a"]})
    s_long = absolute._request_size({"query": "same", "documents": ["a" * 400]})
    assert s_long > s_short + 300


def test_pass5_proc_emfile_still_kills_server_and_raises_gpu_state_error(tmp_path, monkeypatch):
    """Pass 4 P1-1: EMFILE during /proc scan still kills the server, frees its port, and blocks eager via GpuStateError."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    srv_py = tmp_path / "srv_emfile.py"
    srv_py.write_text(
        f"import socket, time; s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); "
        f"s.bind(('127.0.0.1', {port})); s.listen(2); time.sleep(60)\n"
    )
    proc = services._spawn_supervised(
        [sys.executable, str(srv_py)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ),
    )
    deadline = time.monotonic() + 3.0
    while services._port_free(port) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not services._port_free(port)
    orig_scandir = os.scandir
    monkeypatch.setattr(services, "STOP_S", 0.05)
    monkeypatch.setattr(services, "FORCE_STOP_S", 0.05)
    monkeypatch.setattr(services, "PORT_FREE_WAIT_S", 0.2)
    monkeypatch.setattr(services.os, "scandir", lambda p: (_ for _ in ()).throw(OSError(24, "Too many open files")) if p == "/proc" else orig_scandir(p))
    attempts: list[str] = []
    try:
        def run_attempt(attempt):
            attempts.append(attempt.mode)
            services._stop(proc, force=True, port=port, marker="emfile-m")

        with pytest.raises(services.GpuStateError, match="/proc scan failed"):
            runner.first_native({"mode": "compile", "perf_precision": "fp16", "precision": "fp32"}, run_attempt)
        assert attempts == ["compile"]
        assert proc.poll() is not None
        assert services._port_free(port)
    finally:
        monkeypatch.undo()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_pass5_env_stripped_setsid_worker_reaped_by_subreaper_and_client_emfile_blocks_eager(tmp_path, monkeypatch):
    """Pass 4 P1-2: Subreaper captures fast-exiting parent's setsid+env={} worker; client /proc EMFILE blocks eager."""
    pid_file = tmp_path / "orphan.pid"
    cli = (
        "import pathlib, subprocess, sys; "
        "w = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True, env={}); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(w.pid))"
    )
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    with pytest.raises(subprocess.TimeoutExpired):
        aiperf_runner.run_aiperf(
            env, tmp_path / "run_orphan", [],
            command_prefix=[sys.executable, "-c", cli],
            timeout_s=0.35,
        )
    orphan_pid = int(pid_file.read_text().strip())
    assert services._pid_starttime(orphan_pid) is None

    # Now fail /proc scan during client reap -> must raise GpuStateError and block eager.
    orig_scandir = os.scandir
    monkeypatch.setattr(services, "FORCE_STOP_S", 0.05)
    monkeypatch.setattr(
        services.os, "scandir",
        lambda p: (_ for _ in ()).throw(OSError(24, "Too many open files")) if p == "/proc" else orig_scandir(p),
    )
    attempts: list[str] = []
    def run_attempt(attempt):
        attempts.append(attempt.mode)
        aiperf_runner.run_aiperf(
            env, tmp_path / f"run_emfile_{attempt.mode}", [],
            command_prefix=[sys.executable, "-c", "import time; time.sleep(10)"],
            timeout_s=0.1,
        )
    with pytest.raises(services.GpuStateError, match="/proc scan failed"):
        runner.first_native({"mode": "compile", "perf_precision": "fp16", "precision": "fp32"}, run_attempt)
    assert attempts == ["compile"]


def test_pass5_serving_memory_nodes_is_dir_and_two_replicas_preserve_gpu_state_error(tmp_path, monkeypatch):
    """Pass 4 P1-3: Diagnostics IsADirectoryError and cross-thread replica teardown never mask GpuStateError."""
    def make_server_py(path: Path) -> None:
        path.write_text(
            "import http.server, json, sys\n"
            "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def log_message(self, *a): pass\n"
            "    def do_GET(self):\n"
            "        self.send_response(200)\n"
            "        self.send_header('Content-Type', 'application/json')\n"
            "        self.end_headers()\n"
            "        if self.path == '/v1/serving/info':\n"
            "            self.wfile.write(json.dumps({'backend': 'reference', 'precision': 'fp32'}).encode())\n"
            "        else:\n"
            "            self.wfile.write(json.dumps({'ready': True}).encode())\n"
            "http.server.ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()\n"
        )

    srv_py = tmp_path / "srv.py"
    make_server_py(srv_py)
    ports = []
    for _ in range(3):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        s.close()
    p0, p1, p2 = ports
    orig_spawn = services._spawn_supervised
    monkeypatch.setattr(
        services, "_spawn_supervised",
        lambda cmd, **kw: orig_spawn([sys.executable, str(srv_py), "--port", cmd[cmd.index("--port") + 1]], **kw),
    )
    env = Environment({"repo": str(tmp_path), "bundles": str(tmp_path),
                       "serve_python": sys.executable, "ports": {"reference": p0, "candidate": p0 + 100}})
    model = {"model": "m", "catalog_profile": "p", "operation": "generate",
             "candidate": {"bundle": "b", "precision": "fp32", "checkpoint": "c"},
             "reference": {"mode": "compile", "precision": "fp32", "perf_precision": "fp32"}}

    # Part A: memory-nodes.json is a directory -> GpuStateError preserved, eager never attempted.
    srv_out = tmp_path / "srv_out"
    srv_out.mkdir()
    (srv_out / services.MEMORY_NODES).mkdir()
    modes_a: list[str] = []
    def attempt_a(a):
        modes_a.append(a.mode)
        with services.serving(env, model, "reference", srv_out, mode=a.mode, precision="fp32", port=p0):
            raise services.GpuStateError("unclean client survivor")
    with pytest.raises(services.GpuStateError, match="unclean client survivor"):
        runner.first_native(model["reference"], attempt_a)
    assert modes_a == ["compile"]
    assert services._port_free(p0)

    # Part B: serving_replicas(count=2) -> cross-Context exit never masks GpuStateError, both ports freed.
    monkeypatch.setattr(services, "copy_port", lambda _env, _backend, _idx: p2)
    monkeypatch.setattr(services, "gpu_memory_mib", lambda: (1000, 80000))
    monkeypatch.setattr(services, "replicas_that_fit", lambda before, after, count, reserve: 2)
    env2 = Environment({"repo": str(tmp_path), "bundles": str(tmp_path),
                        "serve_python": sys.executable, "ports": {"reference": p1, "candidate": p1 + 100}})
    modes_b: list[str] = []
    def attempt_b(a):
        modes_b.append(a.mode)
        with services.serving_replicas(env2, model, "reference", tmp_path / f"rep-{a.mode}",
                                       count=2, mode=a.mode, precision="fp32", mps_env={}) as svc:
            assert svc["replicas"] == 2
            raise services.GpuStateError("survivor on replica run")
    with pytest.raises(services.GpuStateError, match="survivor on replica run"):
        runner.first_native(model["reference"], attempt_b)
    assert modes_b == ["compile"]
    assert services._port_free(p1) and services._port_free(p2)


def test_pass5_huge_jsonl_enforces_deadline_and_nested_multimodal_sha_parity(tmp_path):
    """Pass 4 P1-4: Large raw JSONL enforces run_aiperf deadline strictly and preserves exact SHA on nested payloads."""
    big = "B" * (32 * 1024 * 1024)
    rec = json.dumps({
        "status": 200, "error": None,
        "metadata": {"x_request_id": "r1", "conversation_id": "0", "benchmark_phase": "profiling"},
        "payload": {"model": "trtmc", "prompt": big},
        "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 1.0}})}],
    }) + "\n"
    src = tmp_path / "src32.jsonl"
    src.write_text(rec)
    cli = tmp_path / "cli32.py"
    cli.write_text(
        f"import os, pathlib, sys; out = pathlib.Path(sys.argv[sys.argv.index('--artifact-dir') + 1]); "
        f"os.link({str(src)!r}, out / 'profile_export_raw.jsonl'); "
        f"(out / '.aiperf_results_ready.json').write_text('{{}}')\n"
    )
    env = Environment({"aiperf": "aiperf", "hf_datasets_cache": str(tmp_path)})
    sess = execution.Session(tmp_path / "led", {"warmup": 0}, lambda: 0.0, lambda o: o, lambda a, b: True, smoke=True)

    # Tight deadline must raise TimeoutExpired rather than returning exit=0 past deadline.
    with execution.session(sess), execution.service({"side": "reference", "mode": "compile", "precision": "fp32"}), execution.workload("w_tight", "quality"):
        t0 = time.monotonic()
        with pytest.raises(subprocess.TimeoutExpired):
            aiperf_runner.run_aiperf(env, tmp_path / "run_tight", [], command_prefix=[sys.executable, str(cli)], timeout_s=0.06)
        assert time.monotonic() - t0 < 0.5

    # Nested multimodal Chat Completions payload (4 MiB base64) has exact SHA parity with canonical JSON.
    nested_payload = {
        "model": "trtmc",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + ("A" * (4 * 1024 * 1024))}},
        ]}],
    }
    nested_dir = tmp_path / "nested"
    nested_dir.mkdir()
    (nested_dir / aiperf_runner.RAW_EXPORT).write_text(json.dumps({
        "status": 200, "error": None,
        "metadata": {"x_request_id": "n1", "conversation_id": "0", "benchmark_phase": "profiling"},
        "payload": nested_payload,
        "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 1.0}})}],
    }) + "\n")
    rows = aiperf_runner.AiperfRun(nested_dir, 0, []).ledger_records()
    assert len(rows) == 1
    assert rows[0]["_request_sha"] == execution._canonical_json_sha256(nested_payload)


def test_pass5_probe_http_json_encode_respects_deadline_and_endheaders_delay_zero_leak(monkeypatch):
    """Pass 4 P1-5 & P1-7: Probe JSON serialization honors deadline; endheaders delay leaks zero bytes after timeout."""
    import http.client

    # P1-5: huge multi-element payload serialization stops at tight deadline without connecting.
    huge_payload = {"request": {"chunks": ["x" * 2048 for _ in range(50000)]}}
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        absolute._probe_http("http://127.0.0.1:1/v1/tasks/classify", huge_payload, timeout_s=0.05)
    assert time.monotonic() - t0 < 0.35

    # P1-7: delay inside HTTPConnection.endheaders cannot transmit bytes to a rebound eager server.
    entered = threading.Event()
    release = threading.Event()
    orig_endheaders = http.client.HTTPConnection.endheaders

    def delayed_endheaders(self, message_body=None, *, encode_chunked=False):
        entered.set()
        release.wait(2.0)
        return orig_endheaders(self, message_body, encode_chunked=encode_chunked)

    monkeypatch.setattr(http.client.HTTPConnection, "endheaders", delayed_endheaders)
    received: list[bytes] = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]

    def accept_eager():
        srv.settimeout(0.4)
        try:
            conn, _ = srv.accept()
            received.append(conn.recv(4096))
            conn.close()
        except OSError:
            pass

    try:
        with pytest.raises(TimeoutError):
            absolute._probe_http(
                f"http://127.0.0.1:{port}/v1/tasks/classify",
                {"request": {"text": "x"}},
                timeout_s=0.06,
                headers={"X-TRTMC-Server-Instance": "old-id"},
            )
        assert entered.is_set()
        t = threading.Thread(target=accept_eager, daemon=True)
        t.start()
        release.set()
        t.join(1.0)
        assert received == []
    finally:
        release.set()
        srv.close()


def test_pass5_health_check_slow_header_and_chunked_503():
    """Pass 4 P1-6: Slow dribbled headers respect total timeout; chunked/truncated 503 latches immediately."""
    # Server A: dribbles headers byte-by-byte -> both health checks bound total wall time.
    def serve_slow_headers(sock):
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            def handle(c):
                try:
                    c.settimeout(1.0)
                    c.recv(1024)
                    for b in b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}":
                        c.sendall(bytes([b]))
                        time.sleep(0.05)
                except OSError:
                    pass
                finally:
                    c.close()
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    # Server B: chunked 503 with stalled/truncated body -> latches 503 / unavailable immediately.
    def serve_chunked_503(sock):
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            def handle(c):
                try:
                    c.settimeout(1.0)
                    c.recv(1024)
                    c.sendall(b"HTTP/1.1 503 Service Unavailable\r\nTransfer-Encoding: chunked\r\n\r\n10\r\n{\"err")
                    time.sleep(0.8)
                except OSError:
                    pass
                finally:
                    c.close()
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    s_slow = socket.socket()
    s_slow.bind(("127.0.0.1", 0))
    s_slow.listen(4)
    p_slow = s_slow.getsockname()[1]
    s_503 = socket.socket()
    s_503.bind(("127.0.0.1", 0))
    s_503.listen(4)
    p_503 = s_503.getsockname()[1]
    threading.Thread(target=serve_slow_headers, args=(s_slow,), daemon=True).start()
    threading.Thread(target=serve_chunked_503, args=(s_503,), daemon=True).start()
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            absolute._probe_health_ready(f"http://127.0.0.1:{p_slow}", timeout_s=0.15)
        assert time.monotonic() - t0 < 0.3

        t1 = time.monotonic()
        status503, _ = absolute._probe_health_ready(f"http://127.0.0.1:{p_503}", timeout_s=0.5)
        assert status503 == 503
        assert time.monotonic() - t1 < 0.2
        assert services._stopped_serving(f"http://127.0.0.1:{p_503}") == "unavailable"
    finally:
        s_slow.close()
        s_503.close()


def test_pass5_merged_covers_shards_multiplicity_and_turn_index(tmp_path):
    """Pass 4 P1-8: _merged_covers_shards enforces turn_index identity and multiplicity, failing closed on gaps."""
    out = tmp_path / "exp"
    (out / "raw_records").mkdir(parents=True)
    t0 = {"status": 200, "metadata": {"conversation_id": "c0", "session_num": 0, "turn_index": 0, "benchmark_phase": "profiling"}}
    t1 = {"status": 200, "metadata": {"conversation_id": "c0", "session_num": 0, "turn_index": 1, "benchmark_phase": "profiling"}}
    (out / "raw_records" / "s0.jsonl").write_text(json.dumps(t0) + "\n" + json.dumps(t1) + "\n")
    (out / aiperf_runner.RAW_EXPORT).write_text(json.dumps(t0) + "\n")
    assert aiperf_runner._merged_covers_shards(out) is False
    (out / aiperf_runner.RAW_EXPORT).write_text(json.dumps(t0) + "\n" + json.dumps(t1) + "\n")
    assert aiperf_runner._merged_covers_shards(out) is True

    # Multiplicity on records without x_request_id/conversation_id (2 identical lines in shard, 1 in merged -> False).
    out2 = tmp_path / "exp2"
    (out2 / "raw_records").mkdir(parents=True)
    noid = json.dumps({"status": 200, "metadata": {"benchmark_phase": "profiling"}, "responses": []})
    (out2 / "raw_records" / "s0.jsonl").write_text(noid + "\n" + noid + "\n")
    (out2 / aiperf_runner.RAW_EXPORT).write_text(noid + "\n")
    assert aiperf_runner._merged_covers_shards(out2) is False
    (out2 / aiperf_runner.RAW_EXPORT).write_text(noid + "\n" + noid + "\n")
    assert aiperf_runner._merged_covers_shards(out2) is True


@pytest.mark.parametrize("field,bad_value", [
    ("compile_probe_timeout_s", -1),
    ("compile_probe_timeout_s", True),
    ("compile_request_timeout_s", 0),
    ("compile_request_timeout_s", float("nan")),
])
def test_pass5_invalid_reference_compile_overrides_rejected_at_config_load(tmp_path, field, bad_value):
    """Pass 4 P1-9: Non-positive / boolean / non-finite compile budget overrides fail fast with ConfigError."""
    import yaml
    from trtmc_aiperf_qual import config as qual_config

    env_path = tmp_path / "env.yaml"
    env_path.write_text(yaml.safe_dump({field: bad_value}))
    with pytest.raises(qual_config.ConfigError, match=field):
        qual_config.load_environment(env_path)


def test_pass5_large_base64_failure_monitored_incrementally_within_deadline(tmp_path):
    """Pass 4 P1-10: Multi-megabyte raw JSONL line with HTTP 500 is caught incrementally without exceeding deadline."""
    run_dir = tmp_path / "big_fail"
    run_dir.mkdir()
    rec = json.dumps({
        "status": 500,
        "error": "compile backend exploded",
        "metadata": {"x_request_id": "big500", "benchmark_phase": "profiling"},
        "payload": {"model": "trtmc", "prompt": "Z" * (16 * 1024 * 1024)},
    }) + "\n"
    (run_dir / aiperf_runner.RAW_EXPORT).write_text(rec)
    monitor = absolute.make_compile_fail_fast({"urls": [], "pids": []}, run_dir, request_timeout_s=5.0)
    t0 = time.monotonic()
    reason = monitor(final=True, deadline=time.monotonic() + 2.0)
    assert reason is not None and "status=500" in reason
    assert time.monotonic() - t0 < 0.5


def test_pass6_high_fd_subreaper_handshake_and_deadline_cleanup(tmp_path, monkeypatch):
    """Pass 5 P1-1: _spawn_supervised uses poll() (safe for FD >= 1024), honors deadline, and cleans up stalled handshakes."""
    import resource

    # 1. Verify high FD (>= 1024) spawn works without select() FD_SETSIZE ValueError when RLIMIT_NOFILE allows it.
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    held: list[int] = []
    try:
        if soft >= 1100:
            for _ in range(1030):
                held.append(os.open(os.devnull, os.O_RDONLY))
            assert held[-1] >= 1024
        log_path = tmp_path / "highfd.log"
        with log_path.open("wb") as log:
            proc = services._spawn_supervised(
                [sys.executable, "-c", "print('ok')"],
                stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(),
                deadline=time.monotonic() + 5.0,
            )
        try:
            assert proc.wait(timeout=5.0) == 0
            assert proc.subreaper_descendants() == {}
        finally:
            if hasattr(proc, "close_reaper"):
                proc.close_reaper()
    finally:
        for fd in held:
            os.close(fd)

    # 2a. Stalled cooperating subreaper honors tight deadline, kills child, confirms ECHILD -> TimeoutExpired.
    real_popen = subprocess.Popen
    reaper_pids: list[int] = []

    def slow_cooperating_reaper(cmd, *args, **kwargs):
        patched = list(cmd)
        patched[2] = patched[2].replace('    send({"event": "spawn"', '    time.sleep(3)\n    send({"event": "spawn"')
        p = real_popen(patched, *args, **kwargs)
        reaper_pids.append(p.pid)
        return p

    monkeypatch.setattr(subprocess, "Popen", slow_cooperating_reaper)
    t0 = time.monotonic()
    with (tmp_path / "stall_coop.log").open("wb") as log:
        with pytest.raises(subprocess.TimeoutExpired):
            services._spawn_supervised(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(),
                hard_timeout_s=0.25, deadline=time.monotonic() + 0.25,
            )
    assert (time.monotonic() - t0) < 2.0
    assert reaper_pids and services._pid_starttime(reaper_pids[0]) is None

    # 2b. Pre-permission timeout (helper stalled before ready) raises TimeoutExpired (R06), while a
    # post-permission non-cooperating helper that fails to confirm clean_exit raises GpuStateError (R02/R06).
    noncoop_pids: list[int] = []

    def slow_pre_ready_reaper(cmd, *args, **kwargs):
        stalled_cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
        p = real_popen(stalled_cmd, *args, **kwargs)
        noncoop_pids.append(p.pid)
        return p

    monkeypatch.setattr(subprocess, "Popen", slow_pre_ready_reaper)
    with (tmp_path / "stall_pre_ready.log").open("wb") as log:
        with pytest.raises(subprocess.TimeoutExpired):
            services._spawn_supervised(
                [sys.executable, "-c", "print('never')"],
                stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(),
                hard_timeout_s=0.15, deadline=time.monotonic() + 0.15,
            )
    assert noncoop_pids and services._pid_starttime(noncoop_pids[0]) is None

    post_perm_pids: list[int] = []

    def slow_post_perm_reaper(cmd, *args, **kwargs):
        patched = list(cmd)
        patched[2] = (
            "import json, os, sys, time\n"
            "ew, cr = int(sys.argv[1]), int(sys.argv[2])\n"
            "os.write(ew, (json.dumps({'event': 'ready', 'subreaper': True}) + '\\n').encode())\n"
            "os.read(cr, 1)\n"
            "time.sleep(30)\n"
        )
        p = real_popen(patched, *args, **kwargs)
        post_perm_pids.append(p.pid)
        return p

    monkeypatch.setattr(subprocess, "Popen", slow_post_perm_reaper)
    with (tmp_path / "stall_post_perm.log").open("wb") as log:
        with pytest.raises(services.GpuStateError, match="subreaper exited abnormally"):
            services._spawn_supervised(
                [sys.executable, "-c", "print('never')"],
                stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(),
                hard_timeout_s=0.25, deadline=time.monotonic() + 0.25,
            )
    assert post_perm_pids and services._pid_starttime(post_perm_pids[0]) is None


def test_pass6_subreaper_wrapped_popen_and_dead_reaper_fail_closed(tmp_path, monkeypatch):
    """Pass 5 P1-2: Transparent Popen wrappers stay supervised; lost subreaper fails closed with GpuStateError."""
    real_popen = subprocess.Popen

    def wrapped_popen(*args, **kwargs):
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", wrapped_popen)
    pid_file = tmp_path / "grandchild.pid"
    child_code = (
        "import os, subprocess, sys; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], "
        "start_new_session=True, env={}); "
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))"
    )
    with (tmp_path / "wrap.log").open("wb") as log:
        proc = services._spawn_supervised(
            [sys.executable, "-c", child_code],
            stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(),
        )
    assert isinstance(proc, services._SupervisedProcess)
    assert proc.wait(timeout=5.0) == 0
    for _ in range(40):
        if pid_file.exists() and pid_file.read_text().strip().isdigit():
            break
        time.sleep(0.05)
    gc_pid = int(pid_file.read_text().strip())
    gc_start = services._pid_starttime(gc_pid)
    assert gc_start is not None
    try:
        desc = proc.subreaper_descendants()
        assert desc is not None and gc_pid in desc
        # Simulate external death of the subreaper while grandchild is still alive -> must fail closed!
        os.kill(proc.reaper_pid, signal.SIGKILL)
        proc._reaper.wait(timeout=2.0)
        _tree, ok, err = services._process_tree_checked(
            proc.pid, root_start=proc.root_start, reaper_pid=proc.reaper_pid, process=proc,
        )
        assert ok is False and "subreaper" in (err or "")
    finally:
        proc.close_reaper(wait_s=0.1)
        if services._pid_starttime(gc_pid) == gc_start:
            os.kill(gc_pid, signal.SIGKILL)


def test_pass6_subreaper_survives_spawning_worker_thread_exit(tmp_path):
    """Pass 5 P1-3: Spawning a supervised process inside a ThreadPoolExecutor thread does NOT die when the thread exits."""
    from concurrent.futures import ThreadPoolExecutor

    log_path = tmp_path / "thread_spawn.log"
    with log_path.open("wb") as log:
        with ThreadPoolExecutor(max_workers=1) as pool:
            proc = pool.submit(
                services._spawn_supervised,
                [sys.executable, "-c", "import time; time.sleep(10)"],
                stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(),
            ).result()
    try:
        time.sleep(0.25)
        assert proc.poll() is None, "subreaper/child was prematurely killed when spawning thread exited!"
        assert proc._reaper.poll() is None
    finally:
        proc.subreaper_kill(signal.SIGKILL)
        proc.close_reaper(wait_s=2.0)
        assert services._pid_starttime(proc.pid) is None


def test_pass6_serving_replicas_preserves_gpu_state_error_over_ordinary_exception(tmp_path, monkeypatch):
    """Pass 5 P1-4: A GpuStateError on one parallel replica is never masked by an ordinary Exception on another."""
    from contextlib import contextmanager

    call_idx = {"n": 0}
    lock = threading.Lock()

    @contextmanager
    def fake_serving(_env, _model, _backend, _out, **_kwargs):
        with lock:
            call_idx["n"] += 1
            idx = call_idx["n"]
        if idx == 1:
            yield {"url": "http://127.0.0.1:9991", "records": None, "pid": None, "mode": "compile"}
        elif idx == 2:
            raise IsADirectoryError("ordinary startup error on replica 1")
        else:
            time.sleep(0.05)
            raise services.GpuStateError("unverified surviving server on replica 2")

    monkeypatch.setattr(services, "serving", fake_serving)
    monkeypatch.setattr(services, "gpu_memory_mib", lambda: (80000, 80000))
    monkeypatch.setattr(services, "replicas_that_fit", lambda *_a, **_k: 3)
    monkeypatch.setattr(services, "copy_port", lambda _env, _backend, idx: 9991 + idx)

    with pytest.raises(services.GpuStateError, match="unverified surviving server"):
        with services.serving_replicas(
            object(), {"name": "m"}, "reference", tmp_path / "srv", count=3, mps_env={},
        ):
            pass


def test_pass6_probe_selection_and_encoding_bounded_on_deep_nested_media():
    """Pass 5 P1-5: Nested multimodal messages/documents do not str()-copy MB strings, and _encode_json_bounded honors deadlines past 256 nodes."""
    big = "X" * (2 * 1024 * 1024)
    chat_payload = {
        "model": "trtmc",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": big}}]} for _ in range(100)],
    }
    rerank_req = {"query": "q", "documents": [{"text": big} for _ in range(100)]}
    t0 = time.monotonic()
    sz_chat = absolute._probe_payload_size("/v1/chat/completions", chat_payload)
    sz_rerank = absolute._request_size(rerank_req)
    key = absolute._probe_payload_key("/v1/chat/completions", chat_payload)
    assert sz_chat > 0 and sz_rerank > 0 and key.startswith("/v1/chat/completions:")
    assert time.monotonic() - t0 < 0.1

    # 300-node list where the 300th node is a 24 MiB string: _is_small_json returns False so _encode_json_bounded checks deadline!
    deep_payload = {"items": [{"i": i} for i in range(280)] + [{"blob": "A" * (24 * 1024 * 1024)}]}
    assert absolute._is_small_json(deep_payload) is False
    deadline = time.monotonic() + 0.02

    def check():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("deadline exceeded")
        return left

    t1 = time.monotonic()
    with pytest.raises(TimeoutError):
        absolute._encode_json_bounded(deep_payload, check)
    assert time.monotonic() - t1 < 0.2


def test_pass6_escaped_huge_payload_ledger_and_fifo_deadline(tmp_path):
    """Pass 5 P1-6: Escaped/non-ASCII multi-MB strings stream canonical SHA identically, and FIFO ledger writes honor deadline."""
    from trtmc_aiperf_qual import execution

    # 1. Canonical SHA parity on escaped + raw UTF-8 + surrogate-pair string spanning 64 KiB boundaries.
    chunk_a = "A" * 65530 + "\\n" + "😀" + "B" * 65530 + "\t" + "中" * 100
    payload = {"model": "trtmc", "prompt": chunk_a, "nested": {"z": 1, "a": "hello\nworld😀"}}
    raw_line = json.dumps({"payload": payload}, ensure_ascii=False).encode("utf-8")
    p = tmp_path / "esc.jsonl"
    p.write_bytes(raw_line + b"\n")
    expected_sha = execution._canonical_json_sha256(payload)
    with open(p, "rb") as h:
        fields, _, _, to, _, pspan, _ = aiperf_runner._stream_extract_object_fields(
            h, 0, want_fields=frozenset(), track_payload_span=True,
        )
        assert not to and fields is not None and pspan is not None
        got_sha, sha_to, _ = aiperf_runner._canonical_sha_of_json_span(h, pspan[0], pspan[1])
    assert not sha_to and got_sha == expected_sha

    # Expired deadline aborts immediately during escaped streaming.
    with open(p, "rb") as h:
        got_sha2, sha_to2, _ = aiperf_runner._canonical_sha_of_json_span(
            h, pspan[0], pspan[1], deadline=time.monotonic() - 1.0,
        )
    assert sha_to2 is True and got_sha2 is None

    # 2. Readerless FIFO as execution.jsonl -> Session.record fails closed with LedgerIntegrityError immediately (R23).
    fifo_dir = tmp_path / "fifo_sess"
    fifo_dir.mkdir()
    fifo_path = fifo_dir / "execution.jsonl"
    os.mkfifo(fifo_path)
    run_dir = tmp_path / "r0"
    run_dir.mkdir()
    (run_dir / aiperf_runner.RAW_EXPORT).write_text(
        json.dumps({
            "status": 200, "metadata": {"conversation_id": "c0", "benchmark_phase": "profiling"},
            "payload": {"model": "trtmc", "prompt": "hi"},
            "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 5.0}, "request_id": "r1"})}],
        }) + "\n"
    )
    session = execution.Session(
        out=fifo_dir, measurement={}, gpu_probe=lambda: None,
        work_evidence=lambda _obs: None, same_work=lambda _a, _b: True,
    )
    run = aiperf_runner.AiperfRun(run_dir, 0, ["aiperf"])
    meta = {
        "name": "w", "role": "quality", "identity": {"side": "reference", "mode": "compile"},
        "gpu_busy_percent": None, "warmup": False,
    }
    t0 = time.monotonic()
    with pytest.raises(execution.LedgerIntegrityError, match="non-regular file"):
        session.record(run, meta, deadline=time.monotonic() + 0.08, strict_deadline=True)
    assert time.monotonic() - t0 < 0.2
    assert session.batches == []


def test_pass6_probe_http_cross_thread_urlopen_and_stalled_putheader_zero_bytes(monkeypatch):
    """Pass 5 P1-7: Cross-thread urlopen + stall inside HTTPConnection.putheader aborts with 0 connections/bytes sent."""
    import http.client
    import urllib.request

    received = {"conns": 0}
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    def accept_loop():
        while True:
            try:
                c, _ = srv.accept()
            except OSError:
                return
            received["conns"] += 1
            c.close()

    threading.Thread(target=accept_loop, daemon=True).start()
    absolute._install_http_probe_guards()
    real_urlopen = urllib.request.urlopen
    real_putheader = http.client.HTTPConnection.putheader
    gate = threading.Event()
    stalled_once = {"done": False}

    def cross_thread_urlopen(req, *args, **kwargs):
        out: dict[str, Any] = {}

        def worker():
            try:
                out["resp"] = real_urlopen(req, *args, **kwargs)
            except BaseException as err:
                out["err"] = err

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        t.join(timeout=1.0)
        if "err" in out:
            raise out["err"]
        return out.get("resp")

    def stalling_putheader(self, header, *values):
        if not stalled_once["done"] and str(header).lower() == "content-type":
            stalled_once["done"] = True
            gate.wait(timeout=0.4)
        return real_putheader(self, header, *values)

    monkeypatch.setattr(urllib.request, "urlopen", cross_thread_urlopen)
    monkeypatch.setattr(http.client.HTTPConnection, "putheader", stalling_putheader)
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            absolute._probe_http(
                f"http://127.0.0.1:{port}/v1/completions",
                {"model": "trtmc", "prompt": "hi", "max_tokens": 1},
                timeout_s=0.08,
                headers={"X-TRTMC-Server-Instance": "inst-cross-thread-1"},
            )
        assert time.monotonic() - t0 < 0.35
        gate.set()
        time.sleep(0.15)
        assert received["conns"] == 0, "aborted cross-thread probe connected to server after timeout!"
    finally:
        gate.set()
        srv.close()


def test_pass6_fail_fast_incomplete_large_line_and_truncate_rewrite_longer(tmp_path):
    """Pass 5 P1-8: Incomplete >32KiB line never advances offset; truncate-and-rewrite-longer on same inode is rescanned."""
    run_dir = tmp_path / "inc_rew"
    run_dir.mkdir()
    raw = run_dir / aiperf_runner.RAW_EXPORT

    # 1. Incomplete 40 KiB line (no trailing newline), then completed with status 503.
    part1 = '{"payload":{"prompt":"' + ("P" * 40000) + '"}'
    raw.write_text(part1)
    monitor = absolute.make_compile_fail_fast({"urls": [], "pids": []}, run_dir, request_timeout_s=5.0)
    assert monitor() is None
    with raw.open("a") as h:
        h.write(',"status":503,"error":"compile crashed"}\n')
    reason = monitor()
    assert reason is not None and "503" in reason

    # 2. Same inode truncated and rewritten LONGER with a 503 record at byte 0 followed by valid lines.
    run_dir2 = tmp_path / "rew_longer"
    run_dir2.mkdir()
    raw2 = run_dir2 / aiperf_runner.RAW_EXPORT
    ok_rec = json.dumps({"status": 200, "metadata": {"x_request_id": "ok1"}}) + "\n"
    raw2.write_text(ok_rec)
    monitor2 = absolute.make_compile_fail_fast({"urls": [], "pids": []}, run_dir2, request_timeout_s=5.0)
    assert monitor2() is None
    bad_rec = json.dumps({"status": 503, "error": "rewritten failure", "metadata": {"x_request_id": "bad0"}}) + "\n"
    with raw2.open("r+") as h:
        h.truncate(0)
        h.seek(0)
        h.write(bad_rec + ok_rec + ok_rec)
    reason2 = monitor2(final=True, deadline=time.monotonic() + 2.0)
    assert reason2 is not None and "503" in reason2


def test_pass6_fail_fast_resumable_intra_line_cursor_and_escaped_newline_speed(tmp_path):
    """Pass 5 P1-9: Huge escaped-newline line advances monotonically across poll slices and catches 503 fast."""
    run_dir = tmp_path / "huge_esc"
    run_dir.mkdir()
    raw = run_dir / aiperf_runner.RAW_EXPORT
    # 16 MiB of escaped newlines (\\n) followed by status 503.
    payload_str = "\\n" * (8 * 1024 * 1024)
    raw.write_bytes(b'{"payload":{"prompt":"' + payload_str.encode("ascii") + b'"},"status":503,"error":"escaped503"}\n')

    # Verify resumable cursor progresses across tight 2 ms slices without resetting to 0.
    cursor = None
    offset = 0
    seen_positions: list[int] = []
    found_reason = None
    for _ in range(200):
        entries, offset, eof, ok, cursor, _ = aiperf_runner._iter_jsonl_summaries_resumable(
            raw, start_offset=offset, want_fields=frozenset({"status", "error", "metadata"}),
            deadline=time.monotonic() + 0.004, cursor=cursor,
        )
        assert ok is True
        if cursor is not None:
            seen_positions.append(cursor.file_pos)
        for fields, _, _ in entries:
            if fields.get("status") == 503:
                found_reason = fields
        if eof or found_reason is not None:
            break
    assert found_reason is not None and found_reason.get("error") == "escaped503"
    if len(seen_positions) >= 2:
        assert seen_positions == sorted(seen_positions) and seen_positions[-1] > seen_positions[0]

    # Full monitor(final=True) completes fast (< 1.5s) on the 16 MiB escaped-newline line.
    monitor = absolute.make_compile_fail_fast({"urls": [], "pids": []}, run_dir, request_timeout_s=5.0)
    t0 = time.monotonic()
    reason = monitor(final=True, deadline=time.monotonic() + 2.0)
    assert reason is not None and "503" in reason
    assert time.monotonic() - t0 < 1.5


def test_pass6_overflowed_error_and_responses_preserved_and_fail_closed(tmp_path):
    """Pass 5 P1-10: >512KiB error objects still fail fast/unanswered; >512KiB response bodies preserve timing/work."""
    from trtmc_aiperf_qual import execution

    run_dir = tmp_path / "overflow_cases"
    run_dir.mkdir()
    big_msg = "E" * (600 * 1024)
    err_rec = {
        "status": 200,
        "error": {"type": "TimeoutError", "message": big_msg},
        "metadata": {"conversation_id": "c_err", "benchmark_phase": "profiling"},
        "payload": {"model": "trtmc", "prompt": "p"},
    }
    big_body = json.dumps({
        "request_id": "req-big-resp",
        "trtmc_timing": {"model_call_ms": 17.5},
        "trtmc_observation": {"output_tokens": 9},
        "result": {"image_base64": "B" * (600 * 1024)},
    })
    ok_big_resp = {
        "status": 200,
        "metadata": {"conversation_id": "c_ok", "benchmark_phase": "profiling"},
        "payload": {"model": "trtmc", "prompt": "p2"},
        "responses": [{"text": big_body}],
    }
    (run_dir / aiperf_runner.RAW_EXPORT).write_text(json.dumps(err_rec) + "\n" + json.dumps(ok_big_resp) + "\n")

    # 1. Fail-fast monitor catches the overflowed error object.
    monitor = absolute.make_compile_fail_fast({"urls": [], "pids": []}, run_dir, request_timeout_s=5.0)
    reason = monitor(final=True, deadline=time.monotonic() + 3.0)
    assert reason is not None and "TimeoutError" in reason

    # 2. ledger_records + Session.record marks err_rec invalid and extracts valid timing + work from ok_big_resp.
    run = aiperf_runner.AiperfRun(run_dir, 0, ["aiperf"])
    recs = run.ledger_records()
    assert len(recs) == 2
    assert absolute.unanswered(recs[0]) is True
    assert absolute.unanswered(recs[1]) is False
    sess = execution.Session(
        out=tmp_path / "sess", measurement={}, gpu_probe=lambda: None,
        work_evidence=lambda obs: obs.get("output_tokens"), same_work=lambda a, b: a == b,
    )
    sess.record(run, {
        "name": "w", "role": "quality", "identity": {"side": "reference", "mode": "compile"},
        "gpu_busy_percent": None, "warmup": False,
    })
    rows = sess.batches[0]["records"]
    assert rows[0]["valid"] is False
    assert rows[1]["valid"] is True and rows[1]["model_call_ms"] == 17.5 and rows[1]["work"] == 9
    assert rows[1]["output_ref"]["request_id"] == "req-big-resp"


def test_pass6_large_image_request_preserves_nested_control_fields_in_ledger(tmp_path):
    """Pass 5 P1-11: Large payload.request media keeps nested num_steps/guidance_scale/height/width identically to raw_records."""
    from trtmc_aiperf_qual import suites

    run_dir = tmp_path / "img_ctrl"
    run_dir.mkdir()
    rec = {
        "status": 200,
        "metadata": {"conversation_id": "img0", "benchmark_phase": "profiling"},
        "payload": {
            "request": {
                "image": "I" * 80000,
                "num_steps": 4,
                "guidance_scale": 7.5,
                "height": 512,
                "width": 512,
                "media_type": "image",
            }
        },
        "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 22.0}, "request_id": "ri1"})}],
    }
    (run_dir / aiperf_runner.RAW_EXPORT).write_text(json.dumps(rec) + "\n")
    run = aiperf_runner.AiperfRun(run_dir, 0, ["aiperf"])
    raw_rec = run.raw_records()[0]
    ledger_rec = run.ledger_records()[0]
    assert suites.unstated_defaults(ledger_rec["payload"]["request"], "image_to_image") == suites.unstated_defaults(
        raw_rec["payload"]["request"], "image_to_image",
    ) == []
    assert ledger_rec["payload"]["request"]["num_steps"] == 4
    assert ledger_rec["payload"]["request"]["guidance_scale"] == 7.5


def test_pass6_wait_ready_handles_proc_task_eio_without_premature_exit(tmp_path, monkeypatch):
    """Pass 5 P1-12: EIO on /proc/<pid>/task never fools _wait_ready into treating live exporter workers as finished."""
    import errno

    out = tmp_path / "eio_wait"
    out.mkdir()
    (out / aiperf_runner.READY_MARKER).write_text("ready")
    (out / aiperf_runner.RAW_EXPORT).write_text(json.dumps({"status": 200, "metadata": {"x_request_id": "ok"}}) + "\n")
    exporter = tmp_path / "exporter.py"
    exporter.write_text(
        "import json, sys, time\n"
        "time.sleep(0.22)\n"
        "with open(sys.argv[1], 'a') as h:\n"
        "    h.write(json.dumps({'status': 503, 'metadata': {'x_request_id': 'late503'}}) + '\\n')\n"
    )
    child_script = (
        "import subprocess, sys; "
        f"subprocess.Popen([sys.executable, {str(exporter)!r}, {str(out / aiperf_runner.RAW_EXPORT)!r}], "
        "start_new_session=True)"
    )
    with (tmp_path / "cli.log").open("wb") as log:
        proc = services._spawn_supervised(
            [sys.executable, "-c", child_script],
            stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(),
        )
    try:
        assert proc.wait(timeout=5.0) == 0
        real_scandir = os.scandir

        def eio_task_scandir(path="."):
            if str(path).startswith("/proc/") and str(path).endswith("/task"):
                raise OSError(errno.EIO, "simulated /proc task EIO")
            return real_scandir(path)

        monkeypatch.setattr(os, "scandir", eio_task_scandir)
        proc_info = {
            "pid": proc.pid,
            "marker": "m-eio",
            "root_start": proc.root_start,
            "min_start": None,
            "process": proc,
            "reaper_pid": proc.reaper_pid,
            "tree": {},
        }
        t0 = time.monotonic()
        ready = aiperf_runner._wait_ready(out, timeout_s=3.0, exit_code=0, proc_info=proc_info)
        elapsed = time.monotonic() - t0
        assert ready is True
        assert elapsed >= 0.18
        assert "late503" in (out / aiperf_runner.RAW_EXPORT).read_text()
    finally:
        proc.subreaper_kill(signal.SIGKILL)
        proc.close_reaper(wait_s=2.0)


def test_pass6_walk_matching_propagates_raw_records_eio(tmp_path, monkeypatch):
    """Pass 5 P1-13: EIO on raw_records/ fails closed in _merged_covers_shards, final monitor scan, and raw_records()."""
    import errno

    out = tmp_path / "eio_dir"
    (out / "raw_records").mkdir(parents=True)
    (out / "raw_records" / "s0.jsonl").write_text(json.dumps({"status": 503, "metadata": {"x_request_id": "bad"}}) + "\n")
    (out / aiperf_runner.RAW_EXPORT).write_text(json.dumps({"status": 200, "metadata": {"x_request_id": "ok"}}) + "\n")

    real_scandir = os.scandir

    def eio_raw_records(path="."):
        if Path(path).name == "raw_records":
            raise OSError(errno.EIO, "simulated raw_records EIO")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", eio_raw_records)
    assert aiperf_runner._merged_covers_shards(out) is False
    monitor = absolute.make_compile_fail_fast({"urls": [], "pids": []}, out, request_timeout_s=5.0)
    with pytest.raises(TimeoutError, match="enumerate"):
        monitor(final=True, deadline=time.monotonic() + 1.0)
    with pytest.raises(OSError):
        aiperf_runner.AiperfRun(out, 0, ["aiperf"]).raw_records()


def test_pass7_subreaper_handshake_read_eio_and_killed_reaper_fail_closed(tmp_path, monkeypatch):
    """Pass 6 P1-1/P1-2: Handshake EIO cleans up child cleanly; externally killed reaper fails closed with GpuStateError."""
    import errno

    # 1. Event-pipe read EIO triggers cleanup, closes FDs, and lets caller recover safely.
    pid_file = tmp_path / "eio_child.pid"
    child_code = (
        f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
    )
    real_read = os.read
    real_poll = services._poll_fd_readable
    injected = []

    def fault_poll(fd, sec):
        ready = real_poll(fd, sec)
        if ready and not injected:
            injected.append(fd)
        return ready

    def fault_read(fd, n):
        if fd in injected:
            raise OSError(errno.EIO, "simulated event pipe EIO")
        return real_read(fd, n)

    fd_before = len(os.listdir("/proc/self/fd"))
    monkeypatch.setattr(services, "_poll_fd_readable", fault_poll)
    monkeypatch.setattr(os, "read", fault_read)
    with (tmp_path / "eio.log").open("wb") as log:
        with pytest.raises(OSError):
            services._spawn_supervised(
                [sys.executable, "-c", child_code],
                stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(),
                deadline=time.monotonic() + 3.0,
            )
    assert len(os.listdir("/proc/self/fd")) == fd_before
    if pid_file.exists() and pid_file.read_text().strip().isdigit():
        assert services._pid_starttime(int(pid_file.read_text().strip())) is None


def test_pass7_subreaper_exit_code_preserved_across_kill9(tmp_path):
    """Pass 6 P1-14: Non-zero child exit code is never overwritten with 0 after subreaper closes."""
    with (tmp_path / "rc29.log").open("wb") as log:
        proc = services._spawn_supervised(
            [sys.executable, "-c", "import sys; sys.exit(29)"],
            stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(),
        )
    try:
        assert proc.wait(timeout=5.0) == 29
        proc.subreaper_kill(signal.SIGKILL)
        proc.close_reaper(wait_s=2.0)
        assert proc.returncode == 29
        assert proc.poll() == 29
        assert proc.wait(timeout=1.0) == 29
    finally:
        proc.close_reaper(wait_s=1.0)


def test_pass7_compile_probe_bounded_selector_and_completions(tmp_path):
    """Pass 6 P1-5: Streaming probe selector extracts diverse shapes for completions and enforces budget."""
    model = {
        "operation": "generate",
        "reference": {"compile_probe_timeout_s": 5.0},
        "absolute": [{"suite": "comp", "endpoint": "completions"}],
    }
    plans = {
        "comp": [
            {"probe_prompt": "short"},
            {"probe_prompt": "a " * 50},
            {"probe_prompt": "b " * 400},
        ]
    }
    service = {"url": "http://127.0.0.1:18080"}
    probes = absolute.select_compile_probes(model, plans, service)
    assert len(probes) == 2
    assert probes[0][0] == "/v1/completions"
    assert probes[0][1]["prompt"] != probes[1][1]["prompt"]

    # Expired selection deadline immediately raises TimeoutError without copying huge payloads.
    token = absolute._PROBE_SELECT_DEADLINE.set(time.monotonic() - 1.0)
    try:
        with pytest.raises(TimeoutError, match="compile probe selection exceeded"):
            absolute.select_compile_probes(model, plans, service)
    finally:
        absolute._PROBE_SELECT_DEADLINE.reset(token)


def test_pass7_streaming_whitespace_del_sha_and_observation_overflow(tmp_path):
    """Pass 6 P1-6/P1-11/P1-12/P1-13: 1.5MB whitespace fast-skip, DEL (\x7f) SHA parity, observation overflow & controls parity."""
    import hashlib

    out = tmp_path / "run_ws"
    out.mkdir()
    raw = out / aiperf_runner.RAW_EXPORT

    # 1. 1.5 MB trailing whitespace parses in milliseconds under tight deadline.
    raw.write_text(
        '{"metadata":{"benchmark_phase":"profiling"},"status":200,"payload":{"prompt":"hello"}'
        + " " * 1_500_000
        + "}\n"
    )
    run = aiperf_runner.AiperfRun(out, 0, ["aiperf"])
    t0 = time.monotonic()
    recs = run.ledger_records(deadline=time.monotonic() + 0.5, strict_deadline=True)
    assert len(recs) == 1
    assert (time.monotonic() - t0) < 0.3

    # 2. DEL (\x7f) canonical SHA matches json.dumps(..., sort_keys=True, separators=(',', ':')) for both ensure_ascii modes.
    for ensure_ascii in (False, True):
        payload = {"prompt": "a\x7fb", "pad": "Z" * 300_000}
        raw.write_text(json.dumps({"metadata": {"benchmark_phase": "profiling"}, "status": 200, "payload": payload}, ensure_ascii=ensure_ascii) + "\n")
        expected = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert expected == execution._canonical_json_sha256(payload)
        light = run.ledger_records(deadline=time.monotonic() + 2.0, strict_deadline=True)[0]
        assert light["_request_sha"] == expected

    # 3. Overflowed trtmc_observation preserves valid timing, extracts small work fields, and marks truncation.
    big = "m" * 730_000
    obs_body = {"trtmc_timing": {"model_call_ms": 19.75}, "id": "ri", "trtmc_observation": {"output_tokens": 9, "text": big}, "usage": {"prompt_tokens": 4}}
    raw.write_text(json.dumps({"metadata": {"benchmark_phase": "profiling"}, "status": 200, "payload": {"prompt": "hi"}, "responses": [{"text": json.dumps(obs_body)}]}) + "\n")
    light = run.ledger_records(deadline=time.monotonic() + 2.0, strict_deadline=True)[0]
    assert "responses" not in (light.get("_overflow_fields") or [])
    resp_obj = json.loads(light["responses"][0]["text"])
    assert resp_obj["_observation_truncated"] is True
    assert resp_obj["trtmc_timing"]["model_call_ms"] == 19.75
    assert resp_obj["trtmc_observation"] == {"output_tokens": 9}

    # 4. media_type and image/video controls survive streaming >256 keys without false unstated_defaults.
    controls = {"num_steps": 28, "guidance_scale": 7.5, "width": 1024, "height": 768, "media_type": "video"}
    req_payload = {"request": {"image_path": {"$file": {"b64": "Z" * 400_000}}, **{f"k{i}": i for i in range(260)}, **controls}}
    raw.write_text(json.dumps({"metadata": {"benchmark_phase": "profiling"}, "status": 200, "payload": req_payload}) + "\n")
    light_req = run.ledger_records(deadline=time.monotonic() + 2.0, strict_deadline=True)[0]["payload"]["request"]
    for k, v in controls.items():
        assert light_req[k] == v


def test_pass7_late_jsonl_rewrite_same_inode_and_fifo_diagnostic_nonblocking(tmp_path):
    """Pass 6 P1-9/P1-10/P1-15: Same-inode rewrite rescans to catch 503; FIFO diagnostic path never blocks teardown."""
    # 1. Same-inode rewrite with same size triggers rescan and catches 503.
    out = tmp_path / "rewrite"
    out.mkdir()
    raw = out / aiperf_runner.RAW_EXPORT
    line_200 = json.dumps({"status": 200, "metadata": {"x_request_id": "req-0001"}}) + "\n"
    line_503 = json.dumps({"status": 503, "metadata": {"x_request_id": "req-0001"}}) + "\n"
    assert len(line_200) == len(line_503)
    raw.write_text(line_200)
    monitor = absolute.make_compile_fail_fast({"urls": [], "pids": []}, out, request_timeout_s=5.0)
    assert monitor(final=False, deadline=time.monotonic() + 1.0) is None
    with raw.open("r+b") as h:
        h.seek(0)
        h.write(line_503.encode("utf-8"))
        h.flush()
    reason = monitor(final=True, deadline=time.monotonic() + 1.0)
    assert reason is not None and "503" in reason

    # 2. Pre-created readerless FIFO at diagnostic path never blocks _atomic_write_text and is replaced cleanly.
    fifo = tmp_path / "compile-probe.json"
    os.mkfifo(fifo)
    t0 = time.monotonic()
    services._atomic_write_text(fifo, json.dumps({"probe": True}))
    assert (time.monotonic() - t0) < 0.5
    assert fifo.is_file() and json.loads(fifo.read_text()) == {"probe": True}


def test_pass8_fifo_server_paths_rejected_without_blocking(tmp_path):
    """F20/logfifo: Readerless FIFO at command.json or server.log fails fast with ServiceError instead of hanging."""
    for name in ("command.json", "server.log"):
        path = tmp_path / name
        os.mkfifo(path)
        t0 = time.monotonic()
        with pytest.raises(services.ServiceError):
            if name == "command.json":
                services._write_regular_text(path, "[]")
            else:
                services._open_regular_file(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, "w")
        assert (time.monotonic() - t0) < 0.5


def test_pass8_corrupt_newline_shard_and_dense_escaped_quotes_overflow(tmp_path):
    """F04/F09/spec-shard/spec-overflow: Corrupt newline-terminated raw shard fails closed on final=True,
    and megabyte dense escaped-quote error messages scan fast within tight budgets."""
    # 1. Corrupt newline-terminated line recorded during live poll still fails closed on final=True.
    shard_dir = tmp_path / "shard"
    (shard_dir / "raw_records").mkdir(parents=True)
    part = shard_dir / "raw_records" / "part.jsonl"
    part.write_text('{"status": 200}\n{not-valid-json\n', encoding="utf-8")
    mon = absolute.make_compile_fail_fast({"urls": [], "pids": []}, shard_dir, request_timeout_s=5.0)
    assert mon(final=False, deadline=time.monotonic() + 1.0) is None
    reason = mon(final=True, deadline=time.monotonic() + 1.0)
    assert reason is not None and "unreadable or truncated" in reason

    # 2. Dense escaped-quote 2MB error message completes fast via hybrid SIMD+regex _scan_json_string_end.
    ov_dir = tmp_path / "overflow"
    ov_dir.mkdir()
    raw = ov_dir / aiperf_runner.RAW_EXPORT
    inner_msg = json.dumps({"error": {"code": "server_error", "message": '"' * 500_000}})
    rec = {"status": 503, "metadata": {"benchmark_phase": "warmup"}, "error": {"type": "BackendError", "message": inner_msg}}
    raw.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    mon2 = absolute.make_compile_fail_fast({"urls": [], "pids": []}, ov_dir, request_timeout_s=5.0)
    t0 = time.monotonic()
    reason2 = mon2(final=True, deadline=time.monotonic() + 2.0)
    assert (time.monotonic() - t0) < 1.5
    assert reason2 is not None and "503" in reason2


def test_pass8_probe_http_bounded_large_503_body_and_incomplete_200():
    """F07/F08: _probe_http reads bounded 4 KiB error preview without blocking on 8 MiB 503 body
    and fails closed with IncompleteRead on truncated 200 response."""
    import http.client
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    big_503 = b"Z" * (4 * 1024 * 1024)
    mode = {"kind": "503"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            if n:
                self.rfile.read(n)
            if mode["kind"] == "503":
                self.send_response(503)
                self.send_header("Content-Length", str(len(big_503)))
                self.end_headers()
                try:
                    self.wfile.write(big_503)
                except OSError:
                    pass
            else:
                self.send_response(200)
                self.send_header("Content-Length", "1000")
                self.end_headers()
                try:
                    self.wfile.write(b'{"ok":true}')
                except OSError:
                    pass
                self.close_connection = True

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}"
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="ZZZZ"):
            absolute._probe_http(url, {}, timeout_s=0.5)
        assert (time.monotonic() - t0) < 0.3

        mode["kind"] = "truncated"
        with pytest.raises(http.client.IncompleteRead):
            absolute._probe_http(url, {}, timeout_s=0.5)
    finally:
        srv.shutdown()
        srv.server_close()


def test_pass8_subreaper_sigchld_ign_abrupt_exit_raises_gpu_state_error(monkeypatch):
    """F12: When SIGCHLD is SIG_IGN and subreaper dies abruptly during spawn, _spawn_supervised raises
    GpuStateError (never falling back to eager)."""
    script = services._SUBREAPER_SCRIPT.replace(
        '    send({"event": "spawn",',
        '    os._exit(47)\n    send({"event": "spawn",',
        1,
    )
    old_sig = signal.getsignal(signal.SIGCHLD)
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        monkeypatch.setattr(services, "_SUBREAPER_SCRIPT", script)
        with pytest.raises(services.GpuStateError, match="subreaper exited abnormally"):
            services._spawn_supervised([sys.executable, "-c", "import time; time.sleep(0.1)"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       env=dict(os.environ), deadline=time.monotonic() + 3.0)
    finally:
        signal.signal(signal.SIGCHLD, old_sig)


def test_pass9_r01_retained_artifacts_keep_request_id_path(tmp_path):
    """R01: keep_artifacts=True stores files at scratch/<request_id> while keeping in_flight tokens private."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from trtmc_perf_serving.app import ServingConfig, create_app
    from trtmc_perf_serving.backends.base import Invocation

    class MediaBackend:
        operation = "classify"

        def describe(self):
            return {"backend": "reference", "operation": "classify", "precision": "fp32"}

        def invoke(self, request, artifact_base):
            artifact_base.parent.mkdir(parents=True, exist_ok=True)
            artifact_base.with_suffix(".wav").write_bytes(b"RIFFtestwav")
            return Invocation({"text": "ok"}, 5.0, {})

        def close(self):
            pass

    scratch = tmp_path / "scratch"
    app = create_app(MediaBackend(), ServingConfig(
        records=tmp_path / "records.jsonl", scratch=scratch, base_request={}, keep_artifacts=True,
    ))
    client = TestClient(app)
    resp = client.post(
        "/v1/tasks/classify",
        json={"request": {"text": "hello"}},
        headers={"x-request-id": "req-abc-123"},
    )
    assert resp.status_code == 200
    assert (scratch / "req-abc-123" / "output.wav").is_file()
    assert list(scratch.iterdir()) == [scratch / "req-abc-123"]


def test_pass9_r02_reaped_helper_by_custom_sigchld_blocks_eager(tmp_path, monkeypatch):
    """R02: A custom SIGCHLD handler reaping a SIGKILLed subreaper after spawn permission still raises GpuStateError."""
    reaped: list[tuple[int, int]] = []
    helper: list[subprocess.Popen] = []
    poll_calls = [0]
    real_popen = subprocess.Popen
    real_poll = services._poll_fd_readable

    def reap_handler(*_args):
        while True:
            try:
                pid, st = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if not pid:
                return
            reaped.append((pid, st))

    def capture_popen(cmd, *args, **kwargs):
        patched = list(cmd)
        patched[2] = patched[2].replace('    send({"event": "spawn",', '    time.sleep(3)\n    send({"event": "spawn",', 1)
        p = real_popen(patched, *args, **kwargs)
        helper.append(p)
        return p

    def kill_after_perm(fd, timeout):
        poll_calls[0] += 1
        # Call 1 reads 'ready'; call 2 waits for 'spawn' AFTER permission 'G' was sent.
        if poll_calls[0] == 2 and helper and helper[0].poll() is None:
            os.kill(helper[0].pid, signal.SIGKILL)
            deadline = time.monotonic() + 1.0
            while not reaped and time.monotonic() < deadline:
                time.sleep(0.01)
            helper[0].wait(timeout=1.0)
        return real_poll(fd, timeout)

    old_sig = signal.getsignal(signal.SIGCHLD)
    signal.signal(signal.SIGCHLD, reap_handler)
    try:
        monkeypatch.setattr(subprocess, "Popen", capture_popen)
        monkeypatch.setattr(services, "_poll_fd_readable", kill_after_perm)
        modes: list[str] = []

        def attempt(at):
            modes.append(at.mode)
            if at.mode == "compile":
                services._spawn_supervised(
                    [sys.executable, "-c", "import time; time.sleep(0.2)"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env=dict(os.environ), deadline=time.monotonic() + 3.0,
                )
            return "eager"

        with pytest.raises(services.GpuStateError, match="clean_exit"):
            runner.first_native({"mode": "compile", "precision": "fp32", "perf_precision": "fp32"}, attempt)
        assert modes == ["compile"]
        assert reaped
    finally:
        signal.signal(signal.SIGCHLD, old_sig)


def test_pass9_r03_sigint_during_spawn_and_handoff_leaks_zero_fds_or_processes(tmp_path):
    """R03: Delivering real SIGINT at spawn/handoff lines cleans up helper, child, and FDs with delta 0."""
    target_snippets = ("proc_obj = _SupervisedProcess(", "owner.append(proc_obj)", "return proc_obj")
    src_lines = Path(services.__file__).read_text().splitlines()
    target_linenos = [
        idx + 1 for idx, line in enumerate(src_lines)
        if any(tok in line for tok in target_snippets)
    ]
    # Include the final handed_off = True line immediately before return proc_obj (not the mock-double branch).
    ret_line = max(target_linenos)
    target_linenos.append(ret_line - 1)
    target_linenos = sorted(set(target_linenos))
    assert len(target_linenos) == 4
    for lineno in target_linenos:
        pid_file = tmp_path / f"child_{lineno}.pid"
        owner: list[Any] = []
        fired = [False]

        def trace(frame, event, arg):
            if event == "line" and frame.f_code.co_filename == services.__file__ and frame.f_lineno == lineno and not fired[0]:
                fired[0] = True
                os.kill(os.getpid(), signal.SIGINT)
            return trace

        child_code = (
            f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
        )
        before_fds = len(os.listdir("/proc/self/fd"))
        try:
            sys.settrace(trace)
            with pytest.raises(KeyboardInterrupt):
                try:
                    services._spawn_supervised(
                        [sys.executable, "-c", child_code],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        env=dict(os.environ), deadline=time.monotonic() + 5.0, owner=owner,
                    )
                finally:
                    sys.settrace(None)
                    if owner:
                        services._invoke_stop(owner[0], force=True)
        finally:
            sys.settrace(None)
        assert fired[0]
        if pid_file.exists():
            child_pid = int(pid_file.read_text().strip())
            deadline = time.monotonic() + 2.0
            while services._pid_starttime(child_pid) is not None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert services._pid_starttime(child_pid) is None
        after_fds = len(os.listdir("/proc/self/fd"))
        assert after_fds == before_fds


def test_pass9_r04_pool_interrupt_drains_late_running_replica(tmp_path, monkeypatch):
    """R04: Interrupted ThreadPoolExecutor drain waits for any running replica start and tears it down."""
    from contextlib import contextmanager
    import concurrent.futures

    entered: list[int] = []
    exited: list[int] = []
    copy1_started = threading.Event()
    copy1_release = threading.Event()

    @contextmanager
    def fake_serving(_env, _model, _backend, _out, *, port=0, **_kw):
        entered.append(port)
        if port == 1:
            copy1_started.set()
            copy1_release.wait(2.0)
        try:
            yield {"url": f"http://127.0.0.1:{port}"}
        finally:
            exited.append(port)

    class InterruptingPool(concurrent.futures.ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._once = False

        def shutdown(self, wait=True, *, cancel_futures=False):
            if wait and not self._once:
                self._once = True
                copy1_started.wait(1.0)
                threading.Timer(0.05, copy1_release.set).start()
                raise KeyboardInterrupt("simulated SIGINT during pool join")
            return super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(services, "serving", fake_serving)
    monkeypatch.setattr(services, "ThreadPoolExecutor", InterruptingPool)
    monkeypatch.setattr(services, "gpu_memory_mib", lambda: (0, 100000))
    monkeypatch.setattr(services, "replicas_that_fit", lambda *a, **k: 2)
    monkeypatch.setattr(services, "copy_port", lambda _e, _b, i: i)
    try:
        with pytest.raises(KeyboardInterrupt):
            with services.serving_replicas(Environment({"ports": {"reference": 9000}}), {}, "reference", tmp_path / "r", count=2):
                pass
        assert sorted(exited) == sorted(entered)
        assert 1 in exited
    finally:
        copy1_release.set()
        cancel.EVENT.clear()


def test_pass9_r05_waitid_fallback_preserves_child_exit_code(monkeypatch):
    """R05: When os.waitid raises EPERM/EIO, _waitid_echild routes consumed waitpid status to child exit code."""
    script = services._SUBREAPER_SCRIPT.replace(
        'os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOWAIT | os.WNOHANG)',
        '(_ for _ in ()).throw(PermissionError(errno.EPERM, "injected"))',
        1,
    )
    monkeypatch.setattr(services, "_SUBREAPER_SCRIPT", script)
    code = aiperf_runner._run(
        [sys.executable, "-c", "import sys; sys.exit(29)"],
        subprocess.DEVNULL, dict(os.environ), timeout_s=5.0,
    )
    assert code == 29


def test_pass9_r07_wide_mapping_probe_selection_respects_deadline():
    """R07: Wide top-level request mappings do not copy whole dicts under tight deadlines."""
    wide_req = {"query": "short", "documents": ["d0", "d1"]}
    for idx in range(250_000):
        wide_req[f"k{idx}"] = idx
    wide_req2 = dict(wide_req)
    wide_req2["query"] = "much longer query text for second probe"
    suite = SimpleNamespace(name="rerank", samples=[{"request": wide_req}, {"request": wide_req2}])
    model = {"model": "test-rerank", "operation": "rerank"}
    token = absolute._PROBE_SELECT_DEADLINE.set(time.monotonic() + 0.015)
    t0 = time.monotonic()
    try:
        try:
            selected = absolute.select_suite_compile_probes(model, suite, {"url": "http://127.0.0.1:1"})
            assert isinstance(selected, list)
        except TimeoutError:
            pass
    finally:
        absolute._PROBE_SELECT_DEADLINE.reset(token)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.06


def test_pass9_r08_giant_payload_key_streams_under_deadline_with_sha_parity(tmp_path):
    """R08: A multi-megabyte JSON object key streams canonically under tight deadlines and matches exact SHA."""
    import hashlib

    big_key = "k" * (8 * 1024 * 1024)
    row = {
        "status": 200,
        "metadata": {"conversation_id": "c0", "benchmark_phase": "profiling"},
        "payload": {big_key: 1, "a": 2},
        "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 5.0}, "request_id": "r1"})}],
    }
    p = tmp_path / "giant_key.jsonl"
    p.write_bytes((json.dumps(row) + "\n").encode("utf-8"))
    expected_sha = hashlib.sha256(json.dumps(row["payload"], sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    with open(p, "rb") as h:
        fields, _, _, to, _, pspan, _ = aiperf_runner._stream_extract_object_fields(
            h, 0, want_fields=frozenset(), track_payload_span=True,
        )
        assert not to and fields is not None and pspan is not None
        t0 = time.monotonic()
        sha_to_val, timed_out, _ = aiperf_runner._canonical_sha_of_json_span(
            h, pspan[0], pspan[1], deadline=time.monotonic() + 0.01,
        )
        assert timed_out is True and sha_to_val is None
        assert (time.monotonic() - t0) < 0.08
        sha_ok, timed_out2, _ = aiperf_runner._canonical_sha_of_json_span(
            h, pspan[0], pspan[1], deadline=time.monotonic() + 5.0,
        )
        assert timed_out2 is False and sha_ok == expected_sha


def test_pass9_r09_whitespace_padded_health_response_still_detects_stall():
    """R09: 524,288 trailing spaces after health numeric fields still parse and detect in-flight stalls."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    pad = " " * 524_288
    body = (
        '{"status":"ready","in_flight":1' + pad
        + ',"oldest_in_flight_s":500' + pad
        + ',"extra":"' + ("x" * 100_000) + '"}'
    ).encode("ascii")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        status, extracted = services._probe_health_ready(f"http://127.0.0.1:{srv.server_port}", timeout_s=2.0)
        assert status == 200
        parsed = json.loads(extracted)
        assert parsed["in_flight"] == 1
        assert parsed["oldest_in_flight_s"] == 500
    finally:
        srv.shutdown()
        srv.server_close()


def test_pass9_r10_r11_r12_interior_corruption_symlink_alias_and_padded_overflow(tmp_path):
    """R10, R11, R12: Interior corruption in huge JSONL fails closed after live polls; internal raw_records
    symlink alias discovers shards; whitespace-padded error overflow advances monotonically."""
    # R10: 4 MiB shard with interior `"width":5x2` corruption.
    out_r10 = tmp_path / "r10"
    shard_dir = out_r10 / "nested" / "raw_records"
    shard_dir.mkdir(parents=True)
    good = json.dumps({
        "status": 200, "metadata": {"conversation_id": "c1", "benchmark_phase": "profiling", "x_request_id": "x1"},
        "payload": {"request": {"prompt": "hi", "width": 512}},
        "responses": [{"text": "{}"}],
    }).encode("utf-8") + b"\n"
    clean_big = json.dumps({
        "status": 200, "metadata": {"conversation_id": "c1", "benchmark_phase": "profiling", "x_request_id": "x1"},
        "payload": {"request": {"prompt": "x" * (4 * 1024 * 1024), "width": 512}},
        "responses": [{"text": "{}"}],
    }).encode("utf-8") + b"\n"
    broken_big = clean_big.replace(b'"width": 512', b'"width": 5x2')
    assert broken_big != clean_big
    (out_r10 / aiperf_runner.RAW_EXPORT).write_bytes(good)
    (shard_dir / "part.jsonl").write_bytes(broken_big)
    mon = absolute.make_compile_fail_fast({}, out_r10, request_timeout_s=1.0)
    # Run live poll first (previously advanced offset past invalid huge line!), then final=True.
    mon(final=False, deadline=time.monotonic() + 2.0)
    assert aiperf_runner._merged_covers_shards(out_r10) is False
    final_reason = mon(final=True, deadline=time.monotonic() + 2.0)
    assert final_reason and "unreadable or truncated" in final_reason

    # R11: internal symlink out/nested/raw_records -> out/stage discovers shard 503.
    out_r11 = tmp_path / "r11"
    stage = out_r11 / "stage"
    stage.mkdir(parents=True)
    warm503 = json.dumps({
        "status": 503, "metadata": {"conversation_id": "w1", "benchmark_phase": "warmup"},
        "error": {"type": "BackendError", "message": "compile died"},
    }).encode("utf-8") + b"\n"
    (stage / "part.jsonl").write_bytes(warm503)
    (out_r11 / "nested").mkdir()
    (out_r11 / "nested" / "raw_records").symlink_to(stage)
    assert len(aiperf_runner._walk_matching(out_r11)["shards"]) == 1
    mon11 = absolute.make_compile_fail_fast({}, out_r11, request_timeout_s=1.0)
    reason11 = mon11(final=True, deadline=time.monotonic() + 2.0)
    assert reason11 and "503" in reason11

    # R12: 12 MiB legal whitespace padding after escaped huge error.message progresses across short poll slices.
    out_r12 = tmp_path / "r12"
    out_r12.mkdir()
    inner_err = json.dumps({"error": {"code": "server_error", "message": '"' * 250_000}})
    err_json = json.dumps({"type": "ServerError", "message": inner_err})
    padded_line = (
        '{"status":503,"metadata":{"conversation_id":"p1","benchmark_phase":"warmup"},'
        '"error":' + err_json + (' ' * (12 * 1024 * 1024))
        + ',"responses":[]}\n'
    ).encode("ascii")
    (out_r12 / aiperf_runner.RAW_EXPORT).write_bytes(padded_line)
    mon12 = absolute.make_compile_fail_fast({}, out_r12, request_timeout_s=1.0)
    got_r12 = None
    for _ in range(40):
        got_r12 = mon12(final=False, deadline=time.monotonic() + 0.04)
        if got_r12:
            break
    assert got_r12 and "503" in got_r12


def test_pass9_r13_r14_capacity_matcher_newline_boundary_and_chunk_splits(tmp_path):
    """R13 & R14: Capacity matcher keeps HEAD single-line/boundary semantics and rejects reversed/split false matches."""
    def _cap_rec(msg: str) -> dict[str, Any]:
        return {"status": 422, "error": {"type": "BadRequestError", "message": json.dumps({"error": {"code": "backend_rejected_request", "message": msg}})}}

    assert absolute.capacity_rejection(_cap_rec("retry count exceeded\nMissing KV cache file")) is None
    assert absolute.capacity_rejection(_cap_rec("input exceeded max_length_in_tokens")) is not None
    assert absolute.capacity_rejection(_cap_rec("prompt exceeds prefill profile")) is not None
    assert absolute.capacity_rejection(_cap_rec("request exceeds metadata quota")) is None

    # R14: reversed "prefill profile exceeds" near 32768-byte chunk boundary must NOT be treated as capacity rejection.
    msg_rev = ("x" * 32750) + "prefill profile exceeds quota"
    line_rev = json.dumps({
        "status": 422,
        "metadata": {"conversation_id": "c0", "benchmark_phase": "profiling"},
        "error": {"type": "BadRequestError", "message": json.dumps({"error": {"code": "backend_rejected_request", "message": msg_rev}})},
    }).encode("utf-8") + b"\n"
    out_dir = tmp_path / "cap_rev"
    out_dir.mkdir()
    (out_dir / aiperf_runner.RAW_EXPORT).write_bytes(line_rev)
    mon = absolute.make_compile_fail_fast({}, out_dir, request_timeout_s=1.0)
    reason = mon(final=True, deadline=time.monotonic() + 2.0)
    assert reason and "422" in reason


def test_pass9_r15_r16_r17_disjoint_ids_long_index_join_and_padded_metadata(tmp_path):
    """R15, R16, R17: Disjoint NormalizedSampleId prevents hash/literal aliasing, long IDs join cleanly,
    and whitespace-padded was_cancelled stays True and fails closed on unverifiable scalars."""
    long_id = "q" * 20_000
    norm_long = execution.normalize_sample_id(long_id)
    assert norm_long.startswith("__sha256__:")
    # Idempotent on NormalizedSampleId, but escapes a raw literal string starting with __sha256__:
    assert execution.normalize_sample_id(norm_long) == norm_long
    raw_literal = str(norm_long)
    norm_lit = execution.normalize_sample_id(raw_literal)
    assert norm_lit != norm_long
    assert norm_lit == f"__lit__:{raw_literal}"

    # R16: Long ID joins between inputs.json, raw_export.jsonl, and grades.
    run_dir = tmp_path / "r16"
    run_dir.mkdir()
    (run_dir / "inputs.json").write_text(json.dumps({"data": [{"session_id": long_id}]}))
    (run_dir / aiperf_runner.RAW_EXPORT).write_text(json.dumps({
        "status": 200, "metadata": {"conversation_id": long_id, "benchmark_phase": "profiling"},
        "payload": {"prompt": "hi"},
        "responses": [{"text": json.dumps({"text": "answer", "trtmc_timing": {"model_call_ms": 5.0}})}],
    }) + "\n")
    run = aiperf_runner.AiperfRun(run_dir, 0, ["aiperf"])
    side = absolute.plugin_side(run, [{"gold": "answer"}], grades=[{"conversation_id": long_id, "expected": "answer"}])
    assert len(side["records"]) == 1

    # R17: 530,000 spaces after was_cancelled: true must preserve was_cancelled=True!
    run_r17 = tmp_path / "r17"
    run_r17.mkdir()
    pad = " " * 530_000
    raw_r17 = (
        '{"status":200,"metadata":{"conversation_id":"c1","benchmark_phase":"profiling","was_cancelled":true'
        + pad + '},"payload":{"prompt":"hi"},'
        + '"responses":[{"text":"{\\"trtmc_timing\\":{\\"model_call_ms\\":5.0}}"}]}\n'
    ).encode("ascii")
    (run_r17 / aiperf_runner.RAW_EXPORT).write_bytes(raw_r17)
    sess = execution.Session(
        out=tmp_path / "s17", measurement={}, gpu_probe=lambda: None,
        work_evidence=lambda _obs: None, same_work=lambda _a, _b: True,
    )
    (tmp_path / "s17").mkdir()
    sess.record(aiperf_runner.AiperfRun(run_r17, 0, ["aiperf"]), {
        "name": "w", "role": "quality", "identity": {"side": "reference", "mode": "compile"},
        "gpu_busy_percent": None, "warmup": False,
    })
    assert len(sess.batches) == 1
    assert sess.batches[0]["records"][0]["valid"] is False
    assert sess.batches[0]["records"][0]["output_valid"] is False


def test_pass9_r18_r19_r20_r21_r22_r23_ledger_quarantine_fatal_sigint_cancel_lock_fifo(tmp_path, monkeypatch):
    """R18-R23: Pending-attempt quarantine blocks reload reuse; supersede EIO keeps fatal priority;
    SIGINT right after os.write rolls back; cancel blocks eager; lock respects deadline; reader-FIFO rejected."""
    raw = tmp_path / "raw_ok"
    raw.mkdir()
    (raw / aiperf_runner.RAW_EXPORT).write_text(json.dumps({
        "status": 200, "metadata": {"conversation_id": "c0", "benchmark_phase": "profiling"},
        "payload": {"prompt": "hi"},
        "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 5.0}, "request_id": "r0"})}],
    }) + "\n")
    run = aiperf_runner.AiperfRun(raw, 0, ["aiperf"])
    meta = {
        "name": "w", "role": "quality", "identity": {"side": "reference", "mode": "compile"},
        "gpu_busy_percent": None, "warmup": False,
    }

    # R18 + R19: Failed supersede under GpuStateError writes quarantine sidecar, keeps GpuStateError, blocks reload reuse.
    s18_dir = tmp_path / "s18"
    s18_dir.mkdir()
    s18 = execution.Session(out=s18_dir, measurement={}, gpu_probe=lambda: None,
                            work_evidence=lambda _obs: None, same_work=lambda _a, _b: True)
    real_write = os.write

    def fail_supersede_write(fd, data):
        if bytes(data).startswith(b'{"event": "supersede_failed_attempt"'):
            raise OSError(errno.EIO, "injected supersede EIO")
        return real_write(fd, data)

    def attempt_gpu_fatal(at):
        if at.mode == "compile":
            s18.record(run, meta, deadline=time.monotonic() + 2.0, strict_deadline=True)
            raise services.GpuStateError("gpu wedged")
        return "eager"

    with execution.session(s18), monkeypatch.context() as mp:
        mp.setattr(os, "write", fail_supersede_write)
        with pytest.raises(services.GpuStateError, match="gpu wedged"):
            runner.first_native({"mode": "compile", "precision": "fp32", "perf_precision": "fp32"}, attempt_gpu_fatal)
    reloaded = execution.read_batches(s18_dir / "execution.jsonl")
    assert all(b.get("superseded") for b in reloaded)

    # R20: Real SIGINT immediately after os.write in _append_line_bounded rolls back partial/uncommitted write.
    s20_dir = tmp_path / "s20"
    s20_dir.mkdir()
    ledger20 = s20_dir / "execution.jsonl"
    src_ex = Path(execution.__file__).read_text().splitlines()
    append_def_lineno = next(
        idx + 1 for idx, line in enumerate(src_ex) if line.startswith("def _append_line_bounded(")
    )
    after_write_lineno = next(
        idx + 1 for idx, line in enumerate(src_ex)
        if (idx + 1) > append_def_lineno and "if n <= 0:" in line
    )
    fired20 = [False]

    def trace20(frame, event, arg):
        if event == "line" and frame.f_code is execution._append_line_bounded.__code__ and frame.f_lineno == after_write_lineno and not fired20[0]:
            fired20[0] = True
            os.kill(os.getpid(), signal.SIGINT)
        return trace20

    try:
        sys.settrace(trace20)
        with pytest.raises(KeyboardInterrupt):
            execution._append_line_bounded(ledger20, b'{"batch_id":0,"records":[]}\n', deadline=time.monotonic() + 2.0)
    finally:
        sys.settrace(None)
    assert fired20[0]
    assert ledger20.read_bytes() == b""

    # R21: Cancellation set during supersede never enters eager.
    s21_dir = tmp_path / "s21"
    s21_dir.mkdir()
    s21 = execution.Session(out=s21_dir, measurement={}, gpu_probe=lambda: None,
                            work_evidence=lambda _obs: None, same_work=lambda _a, _b: True)
    entered_modes: list[str] = []

    def cancel_on_supersede(fd, data):
        n = real_write(fd, data)
        if bytes(data).startswith(b'{"event": "supersede_failed_attempt"'):
            cancel.EVENT.set()
        return n

    def attempt_r21(at):
        entered_modes.append(at.mode)
        if at.mode == "compile":
            s21.record(run, meta, deadline=time.monotonic() + 2.0, strict_deadline=True)
            raise RuntimeError("compile failed")
        return "eager"

    try:
        with execution.session(s21), monkeypatch.context() as mp:
            mp.setattr(os, "write", cancel_on_supersede)
            with pytest.raises(cancel.Cancelled):
                runner.first_native({"mode": "compile", "precision": "fp32", "perf_precision": "fp32"}, attempt_r21)
        assert entered_modes == ["compile"]
    finally:
        cancel.EVENT.clear()

    # R22: Waiting for session lock respects remaining monotonic deadline instead of inheriting another writer's timeout.
    s22_dir = tmp_path / "s22"
    s22_dir.mkdir()
    s22 = execution.Session(out=s22_dir, measurement={}, gpu_probe=lambda: None,
                            work_evidence=lambda _obs: None, same_work=lambda _a, _b: True)
    s22._lock.acquire()
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            s22.record(run, meta, deadline=time.monotonic() + 0.05, strict_deadline=True)
        assert (time.monotonic() - t0) < 0.25
    finally:
        s22._lock.release()

    # R23: FIFO WITH an active reader is rejected before writing (0 bytes drained, LedgerIntegrityError).
    s23_dir = tmp_path / "s23"
    s23_dir.mkdir()
    fifo23 = s23_dir / "execution.jsonl"
    os.mkfifo(fifo23)
    drained = bytearray()
    reader_ready = threading.Event()

    def fifo_reader():
        fd = os.open(fifo23, os.O_RDONLY | os.O_NONBLOCK)
        reader_ready.set()
        try:
            end_at = time.monotonic() + 0.3
            while time.monotonic() < end_at:
                try:
                    chunk = os.read(fd, 4096)
                    if chunk:
                        drained.extend(chunk)
                except BlockingIOError:
                    pass
                time.sleep(0.01)
        finally:
            os.close(fd)

    rt = threading.Thread(target=fifo_reader, daemon=True)
    rt.start()
    assert reader_ready.wait(1.0)
    s23 = execution.Session(out=s23_dir, measurement={}, gpu_probe=lambda: None,
                            work_evidence=lambda _obs: None, same_work=lambda _a, _b: True)
    with pytest.raises(execution.LedgerIntegrityError, match="non-regular file"):
        s23.record(run, meta, deadline=time.monotonic() + 1.0, strict_deadline=True)
    rt.join(timeout=1.0)
    assert len(drained) == 0
    assert s23.batches == []


def test_pass9_client_diagnostic_fifos_fail_fast(tmp_path):
    """Bonus: Readerless FIFOs at run.command.json or run.log fail immediately instead of blocking."""
    env = Environment({"aiperf": "aiperf", "hf_datasets_cache": str(tmp_path / "hf")})
    for suffix in (".command.json", ".log"):
        out = tmp_path / f"run_{suffix.replace('.', '_')}"
        os.mkfifo(out.parent / f"{out.name}{suffix}")
        t0 = time.monotonic()
        with pytest.raises(services.ServiceError):
            aiperf_runner.run_aiperf(
                env, out, [], command_prefix=[sys.executable, "-c", "print('ok')"], timeout_s=0.5,
            )
        assert (time.monotonic() - t0) < 0.2


def test_pr_t1_large_segmentation_mask_preserves_valid_timing_and_work(tmp_path):
    """PR-T1 P1-1: Valid >512 KiB segmentation masks keep valid HTTP 200 timings and fixed-work comparability."""
    from trtmc_aiperf_qual import judge

    mask_rows = [0] * (640 * 480)
    cand_dir, ref_dir = tmp_path / "cand", tmp_path / "ref"
    cand_dir.mkdir()
    ref_dir.mkdir()
    for d, ms in ((cand_dir, 11.5), (ref_dir, 22.0)):
        body = {
            "trtmc_timing": {"model_call_ms": ms},
            "request_id": f"req-{d.name}",
            "trtmc_observation": {"mask": mask_rows, "width": 640, "height": 480},
        }
        row = {
            "metadata": {"benchmark_phase": "profiling", "conversation_id": "0"},
            "status": 200,
            "payload": {"request": {"image_path": "img.png"}},
            "responses": [{"text": json.dumps(body)}],
        }
        (d / aiperf_runner.RAW_EXPORT).write_text(json.dumps(row) + "\n", encoding="utf-8")

    session = execution.Session(
        out=tmp_path,
        measurement={},
        gpu_probe=lambda: 0.0,
        work_evidence=lambda obs: judge.work_signature("segment", obs),
        same_work=lambda a, b: judge.work_check({"work": [a]}, {"work": [b]}) is None,
    )
    for side, d in (("candidate", cand_dir), ("reference", ref_dir)):
        run = aiperf_runner.AiperfRun(directory=d, exit_code=0, command=[])
        meta = {
            "name": "ade20k", "role": "both", "warmup": 0, "expected_requests": 1, "gpu_busy_percent": 0.0,
            "identity": {"side": side, "operation": "segment", "mode": "eager"},
        }
        session.record(run, meta)
    assert all(b["records"][0]["valid"] is True for b in session.batches)
    assert session.batches[0]["records"][0]["model_call_ms"] == pytest.approx(11.5)
    assert session.batches[1]["records"][0]["model_call_ms"] == pytest.approx(22.0)
    assert all(b["records"][0]["work"] == () for b in session.batches)

    # Variable-work generation whose observation is truncated without output_tokens still keeps timing valid
    # while marking work unknown (None) instead of falling back to 0-token usage.
    gen_dir = tmp_path / "gen"
    gen_dir.mkdir()
    gen_body = {
        "trtmc_timing": {"model_call_ms": 14.0},
        "request_id": "gen-1",
        "trtmc_observation": {"text": "x" * 700_000},
        "usage": {"completion_tokens": 0},
    }
    (gen_dir / aiperf_runner.RAW_EXPORT).write_text(
        json.dumps({"metadata": {"benchmark_phase": "profiling", "conversation_id": "0"}, "status": 200,
                    "payload": {"prompt": "hi"}, "responses": [{"text": json.dumps(gen_body)}]}) + "\n",
        encoding="utf-8",
    )
    gen_session = execution.Session(
        out=tmp_path / "gen_out",
        measurement={},
        gpu_probe=lambda: 0.0,
        work_evidence=lambda obs: judge.work_signature("generate", obs),
        same_work=lambda a, b: False,
    )
    gen_run = aiperf_runner.AiperfRun(directory=gen_dir, exit_code=0, command=[])
    gen_session.record(
        gen_run,
        {"name": "mmlu", "role": "both", "warmup": 0, "expected_requests": 1, "gpu_busy_percent": 0.0,
         "identity": {"side": "reference", "operation": "generate", "mode": "eager"}},
    )
    assert gen_session.batches[0]["records"][0]["valid"] is True
    assert gen_session.batches[0]["records"][0]["work"] is None


def test_pr_t1_snapshot_roundtrip_preserves_committed_eager_and_reset_clears_quarantine(tmp_path):
    """PR-T1 P1-2 & P2-7: Snapshot reload keeps committed eager active; reset_ledger clears stale quarantine."""
    ledger = tmp_path / "execution.jsonl"
    session = execution.Session(out=tmp_path, measurement={}, gpu_probe=lambda: 0.0,
                                work_evidence=lambda _obs: (), same_work=lambda _a, _b: True)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / aiperf_runner.RAW_EXPORT).write_text(
        json.dumps({"metadata": {"benchmark_phase": "profiling", "conversation_id": "0"}, "status": 200,
                    "payload": {"prompt": "hi"},
                    "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 5.0}, "trtmc_observation": {}})}]}) + "\n",
        encoding="utf-8",
    )
    run = aiperf_runner.AiperfRun(directory=run_dir, exit_code=0, command=[])
    meta = {"name": "suite", "role": "both", "warmup": 0, "expected_requests": 1, "gpu_busy_percent": 0.0,
            "identity": {"side": "reference", "operation": "encode", "mode": "compile"}}

    with execution.session(session):
        tok1, _aid1 = execution.begin_attempt()
        try:
            start = execution.checkpoint()
            session.record(run, meta)
            execution.supersede(start)
        finally:
            execution.end_attempt(tok1)

        tok2, aid2 = execution.begin_attempt()
        try:
            eager_meta = {**meta, "identity": {**meta["identity"], "mode": "eager"}}
            session.record(run, eager_meta)
            execution.commit_attempt(aid2)
        finally:
            execution.end_attempt(tok2)

    loaded = execution.read_batches(ledger)
    assert loaded[0].get("superseded") is True
    assert not loaded[1].get("superseded")

    snapshot = tmp_path / "execution.rechecked.jsonl"
    execution.write_batches_snapshot(snapshot, loaded)
    reloaded = execution.read_batches(snapshot)
    assert reloaded[0].get("superseded") is True
    assert not reloaded[1].get("superseded")

    # P2-7: Stale quarantine sidecar must not supersede fresh batch_id=0 after reset_ledger.
    execution._quarantine_batches(ledger, [0])
    assert execution._quarantine_path(ledger).is_file()
    execution.reset_ledger(ledger)
    assert not execution._quarantine_path(ledger).is_file()


def test_pr_t1_fstat_failure_does_not_truncate_and_keyboard_interrupt_in_rollback_terminates(tmp_path, monkeypatch):
    """PR-T1 P1-3 & P1-4: Failed initial fstat preserves existing ledger; KeyboardInterrupt in rollback exits loop."""
    ledger = tmp_path / "execution.jsonl"
    original = '{"batch_id": 0, "records": []}\n'
    ledger.write_text(original, encoding="utf-8")

    real_fstat = os.fstat
    calls = {"n": 0}

    def _fail_first_fstat(fd):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(errno.EIO, "transient fstat failure")
        return real_fstat(fd)

    monkeypatch.setattr(os, "fstat", _fail_first_fstat)
    with pytest.raises(OSError, match="transient fstat failure"):
        execution._append_line_bounded(ledger, b'{"batch_id": 1}\n', deadline=time.monotonic() + 1.0)
    monkeypatch.setattr(os, "fstat", real_fstat)
    assert ledger.read_text(encoding="utf-8") == original

    # P1-4: KeyboardInterrupt during _rollback_to_start retries once, truncates back, and raises without looping.
    real_write = os.write
    real_ftruncate = os.ftruncate
    state = {"wrote": False, "trunc_calls": 0}

    def _partial_write(fd, data):
        if not state["wrote"]:
            state["wrote"] = True
            return real_write(fd, bytes(data)[:5])
        raise KeyboardInterrupt("cancel mid-write")

    def _interrupt_first_truncate(fd, size):
        state["trunc_calls"] += 1
        if state["trunc_calls"] == 1:
            raise KeyboardInterrupt("cancel during rollback")
        return real_ftruncate(fd, size)

    monkeypatch.setattr(os, "write", _partial_write)
    monkeypatch.setattr(os, "ftruncate", _interrupt_first_truncate)
    try:
        with pytest.raises(KeyboardInterrupt):
            execution._append_line_bounded(ledger, b'{"batch_id": 2, "records": []}\n', deadline=time.monotonic() + 1.0)
    finally:
        cancel.EVENT.clear()
    assert state["trunc_calls"] == 2
    assert ledger.read_text(encoding="utf-8") == original


def test_pr_t1_singleton_probe_executes_two_http_requests_and_empty_selection_fails(tmp_path):
    """PR-T1 P1-5: Singleton smoke/metric/plugin workloads execute 2 actual HTTP probes; empty selections fail."""
    hits: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            hits.append(self.path)
            payload = json.dumps({"trtmc_timing": {"model_call_ms": 1.0, "compiled_graphs": 1, "graph_breaks": 0}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        service = {"url": url}
        model = {"operation": "encode", "absolute": [{"suite": "s", "metric": "m"}]}
        plans = {"s": [{"request": {"prompt": "only smoke problem"}}]}
        summary = absolute._prepare_and_run_compile_probe(
            Environment({"compile_probe_timeout_s": 5.0}),
            service,
            model,
            lambda: absolute.select_compile_probes(model, plans, service),
            out=tmp_path,
        )
        assert summary is not None
        assert summary["samples_completed"] == 2
        assert len(hits) == 2

        # Empty selection must fail fast instead of silently skipping compile probing.
        with pytest.raises(absolute.CompileBudgetError, match="no executable probe"):
            absolute._prepare_and_run_compile_probe(
                Environment({"compile_probe_timeout_s": 5.0}),
                service,
                {"operation": "encode"},
                lambda: [],
                out=tmp_path / "empty",
            )
    finally:
        server.shutdown()
        server.server_close()


def test_pr_t1_busy_first_shard_does_not_starve_error_in_second_shard(tmp_path):
    """PR-T1 P1-6: Continuously growing shard 1 cannot starve HTTP 500 detection in shard 2."""
    raw_dir = tmp_path / "raw_records"
    raw_dir.mkdir()
    shard1 = raw_dir / "shard_00.jsonl"
    shard2 = raw_dir / "shard_01.jsonl"
    big_200 = json.dumps({"status": 200, "metadata": {"x_request_id": "ok"}, "payload": {"pad": "x" * 200_000}}) + "\n"
    shard1.write_text(big_200 * 30, encoding="utf-8")
    shard2.write_text(json.dumps({"status": 500, "error": "boom", "metadata": {"x_request_id": "bad"}}) + "\n", encoding="utf-8")

    monitor = absolute.make_compile_fail_fast({"urls": [], "pids": []}, tmp_path, request_timeout_s=5.0)
    reason = None
    for _ in range(3):
        with open(shard1, "a", encoding="utf-8") as handle:
            handle.write(big_200 * 5)
        reason = monitor()
        if reason is not None:
            break
    assert reason is not None
    assert "500" in reason


def test_pr_t1_pass2_interrupted_teardown_completes_kill_and_blocks_eager_fallback(monkeypatch):
    """PR-T1 Pass 2 P1-1: KeyboardInterrupt during _stop initial scan still kills the child, closes subreaper,
    and propagates ahead of an ordinary compile body_error so first_native never starts eager fallback."""
    proc = services._spawn_supervised(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ),
    )
    orig_scan = services._process_tree_checked
    injected = {"done": False}

    def interrupt_once(*args, **kwargs):
        if not injected["done"]:
            injected["done"] = True
            raise KeyboardInterrupt("simulated ctrl-c during initial teardown scan")
        return orig_scan(*args, **kwargs)

    monkeypatch.setattr(services, "_process_tree_checked", interrupt_once)
    entered_modes: list[str] = []

    @contextmanager
    def fake_serving(*_args, **_kwargs):
        try:
            yield {"url": "http://127.0.0.1:1", "records": Path("/tmp/r"), "pid": proc.pid}
        finally:
            services._stop(proc, force=False)

    monkeypatch.setattr(services, "serving", fake_serving)

    def attempt(cur):
        entered_modes.append(cur.mode)
        with services.serving_replicas(Environment({}), {"operation": "encode"}, "reference", Path("/tmp"), count=1):
            raise RuntimeError("compile failure before interrupted teardown")

    with pytest.raises(KeyboardInterrupt):
        runner.first_native({"mode": "compile"}, attempt, precisions=["fp32"], modes=["compile", "eager"])

    assert entered_modes == ["compile"]  # eager fallback was NEVER entered
    assert proc.poll() is not None  # compiled child was actually killed
    assert getattr(proc, "_closed", False) is True  # subreaper was closed


def test_pr_t1_pass2_unrelated_proc_permission_error_does_not_abort_clean_run(monkeypatch):
    """PR-T1 Pass 2 P1-2: Unreadable /proc/1/stat on a restricted host does not fail cleanup of a cleanly exited supervised child."""
    proc = services._spawn_supervised(
        [sys.executable, "-c", "pass"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ),
    )
    proc.wait(timeout=5)
    real_open = open

    def deny_pid1(path, *args, **kwargs):
        if str(path) == "/proc/1/stat":
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", deny_pid1)
    tree, verified, err = services._process_tree_checked(
        proc.pid, root_start=proc.root_start, reaper_pid=proc.reaper_pid, process=proc,
    )
    assert tree == {}
    assert verified is True, f"unexpected verification failure: {err}"
    services._stop(proc, force=False)


def test_pr_t1_pass2_aborted_large_export_persists_truncated_partial_evidence(tmp_path):
    """PR-T1 Pass 2 P1-3: When partial raw-export parsing exhausts the parse slice of a tight abort budget,
    Session.record still reserves lock/write budget to persist recovered rows marked truncated=True."""
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    raw_path = out_dir / aiperf_runner.RAW_EXPORT
    # Write 80 valid large records so parsing under a tight budget stops early on the parse slice.
    pad = "x" * 200_000
    lines = [
        json.dumps({
            "status": 200,
            "metadata": {"conversation_id": str(i), "benchmark_phase": "profiling"},
            "payload": {"prompt": f"p{i}", "pad": pad},
            "responses": [{"text": json.dumps({"trtmc_timing": {"model_call_ms": 12.5}, "text": "ok"})}],
        }) + "\n"
        for i in range(80)
    ]
    raw_path.write_text("".join(lines), encoding="utf-8")

    sess = execution.Session(
        out=tmp_path / "ledger", measurement={}, gpu_probe=lambda: None,
        work_evidence=lambda _obs: {"tokens": 1}, same_work=lambda a, b: True,
    )
    run_obj = aiperf_runner.AiperfRun(out_dir, -1, ["aiperf"])
    meta = {
        "name": "w", "role": "quality", "identity": {"side": "reference", "mode": "compile"},
        "gpu_busy_percent": None, "warmup": 0, "expected_requests": 80,
    }
    # Give a very short deadline so ledger_records hits parse_deadline after a prefix; persistence must STILL succeed!
    tight_deadline = time.monotonic() + 0.04
    sess.record(run_obj, meta, deadline=tight_deadline, strict_deadline=False)
    ledger_file = tmp_path / "ledger" / "execution.jsonl"
    assert ledger_file.is_file() and ledger_file.stat().st_size > 0
    assert len(sess.batches) == 1
    persisted = json.loads(ledger_file.read_text(encoding="utf-8").splitlines()[0])
    assert persisted["aiperf_exit"] == -1
    assert len(persisted["records"]) >= 1
    if len(persisted["records"]) < 80:
        assert persisted.get("truncated") is True


def test_pr_t1_sol_sigint_during_prestop_scans_still_stops_server_and_client(tmp_path, monkeypatch):
    """PR-T1 Sol P1: KeyboardInterrupt during server memory_nodes or client initial descendant scan never leaks processes."""
    # Server path: launch a real sleeping process, interrupt memory_nodes, verify _invoke_stop kills it and KI propagates.
    proc = services._spawn_supervised([sys.executable, "-c", "import time; time.sleep(60)"],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      env={**os.environ, services.SERVER_INSTANCE_ENV: "sol-srv-marker"})
    monkeypatch.setattr(services, "_spawn_supervised", lambda *a, **kw: (kw["owner"].append(proc) if kw.get("owner") is not None else None, proc)[1])
    monkeypatch.setattr(services, "_wait_ready", lambda *a, **kw: {"backend": "reference", "mode": "eager"})
    monkeypatch.setattr(services, "memory_nodes", lambda _pid: (_ for _ in ()).throw(KeyboardInterrupt("sigint in numa scan")))
    env = Environment({
        "repo": str(tmp_path), "serve_python": sys.executable,
        "reference_env_root": str(tmp_path / "envs"), "hf_cache": str(tmp_path / "hf"),
        "ports": {"candidate": 19901, "reference": 19902},
    })
    model = {
        "profile": "sol-srv", "catalog_profile": "sol-srv", "operation": "generate",
        "candidate": {"precision": "fp16"}, "reference": {"checkpoint": "org/m", "precision": "fp16"},
    }
    try:
        with pytest.raises(KeyboardInterrupt, match="sigint in numa scan"):
            with services.serving(env, model, "reference", tmp_path / "srv_out", mode="eager"):
                pass
        assert proc.poll() is not None
        assert services._pid_starttime(proc.pid) is None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    # Client path: KeyboardInterrupt during initial _descendants_fast still kills live client and marks verified.
    cproc = services._spawn_supervised([sys.executable, "-c", "import time; time.sleep(60)"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       env={**os.environ, services.SERVER_INSTANCE_ENV: "sol-cli-marker"})
    orig_fast = services._descendants_fast
    fast_calls = {"n": 0}

    def _interrupt_first_fast(*args, **kwargs):
        fast_calls["n"] += 1
        if fast_calls["n"] == 1:
            raise KeyboardInterrupt("sigint in client scan")
        return orig_fast(*args, **kwargs)

    monkeypatch.setattr(services, "_descendants_fast", _interrupt_first_fast)
    proc_info = {
        "pid": cproc.pid, "root_start": getattr(cproc, "root_start", None),
        "process": cproc, "tree": {}, "min_start": None,
        "reaper_pid": getattr(cproc, "reaper_pid", None), "reaped": False,
    }
    try:
        with pytest.raises(KeyboardInterrupt, match="sigint in client scan"):
            aiperf_runner._reap_once(proc_info, "sol-cli-marker")
        assert cproc.poll() is not None
        assert services._pid_starttime(cproc.pid) is None
        assert proc_info["reaped"] is True
    finally:
        if cproc.poll() is None:
            cproc.kill()
            cproc.wait()

    # If _reap_client_tree aborts before verification, proc_info["reaped"] MUST remain False.
    fail_info = {"pid": 999999, "reaped": False}
    monkeypatch.setattr(aiperf_runner, "_reap_client_tree", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("aborted")))
    with pytest.raises(RuntimeError, match="aborted"):
        aiperf_runner._reap_once(fail_info, "m")
    assert fail_info["reaped"] is False


def test_pr_t1_sol_latched_503_propagates_keyboard_interrupt_and_incomplete_export_not_timeout(tmp_path, monkeypatch):
    """PR-T1 Sol P2-1 & P2-2: Latched HTTP 503 never swallows KeyboardInterrupt; incomplete export raises ExportFinalizationError."""
    # P2-1: server sends HTTP 503 header and pauses body; KeyboardInterrupt during wait_for must propagate, not return 503.
    ready_evt = threading.Event()
    release_evt = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    def _drip_503():
        ready_evt.set()
        conn, _ = srv.accept()
        try:
            conn.recv(4096)
            conn.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 100\r\n\r\n{\"reason\":\"compile")
            release_evt.wait(timeout=3.0)
        except OSError:
            pass
        finally:
            conn.close()

    t = threading.Thread(target=_drip_503, daemon=True)
    t.start()
    ready_evt.wait(timeout=2.0)
    real_wait_for = cancel.wait_for

    def _ki_after_latch(fn, *, timeout_s):
        def _wrapped():
            return fn()
        # Let connection latch 503, then raise KeyboardInterrupt from wait_for.
        holder = threading.Thread(target=lambda: real_wait_for(_wrapped, timeout_s=0.15), daemon=True)
        holder.start()
        holder.join(timeout=0.15)
        raise KeyboardInterrupt("ctrl-c during 503 health check")

    monkeypatch.setattr(cancel, "wait_for", _ki_after_latch)
    try:
        with pytest.raises(KeyboardInterrupt, match="ctrl-c during 503"):
            services._probe_health_ready(f"http://127.0.0.1:{port}", timeout_s=1.0)
    finally:
        release_evt.set()
        srv.close()
        t.join(timeout=2.0)
        monkeypatch.setattr(cancel, "wait_for", real_wait_for)

    # P2-2: CLI exits 0 with shard containing 2 records while merged export has only 1 -> ExportFinalizationError (not TimeoutExpired).
    out = tmp_path / "incomplete_export"
    r1 = {"status": 200, "metadata": {"benchmark_phase": "profiling", "x_request_id": "a"}, "responses": []}
    r2 = {"status": 200, "metadata": {"benchmark_phase": "profiling", "x_request_id": "b"}, "responses": []}
    cli = (
        f"import json, pathlib; d = pathlib.Path({str(out)!r}); "
        "(d / 'raw_records').mkdir(parents=True, exist_ok=True); "
        f"(d / 'raw_records' / 's0.jsonl').write_text({(json.dumps(r1) + chr(10) + json.dumps(r2) + chr(10))!r}); "
        f"(d / {aiperf_runner.RAW_EXPORT!r}).write_text({(json.dumps(r1) + chr(10))!r}); "
        f"(d / {aiperf_runner.READY_MARKER!r}).write_text('{{}}')"
    )
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    with pytest.raises(aiperf_runner.ExportFinalizationError, match="export incomplete"):
        aiperf_runner.run_aiperf(
            env,
            out,
            [],
            command_prefix=[sys.executable, "-c", cli],
            timeout_s=30.0,
            poll_interval_s=0.05,
        )


def test_sol_r2_p1_sigint_during_teardown_handler_setup_still_stops_server_and_reaps_client(tmp_path, monkeypatch):
    """Sol R2 P1-1: Real SIGINT arriving during signal handler setup in serve() teardown or _reap_client_tree()
    still terminates supervised server and client processes cleanly and propagates KeyboardInterrupt."""
    # 1. Server teardown: inject real SIGINT on the first signal.signal(SIGINT, ...) call during teardown.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    real_signal = signal.signal
    fired_srv = [False]

    def _sigint_on_first_install(sig, handler):
        if sig == signal.SIGINT and not fired_srv[0]:
            fired_srv[0] = True
            os.kill(os.getpid(), signal.SIGINT)
        return real_signal(sig, handler)

    try:
        monkeypatch.setattr(services, "_spawn_supervised", lambda *a, **k: child)
        monkeypatch.setattr(services, "_wait_ready", lambda *a, **k: {"status": "ok", "backend": "trtmc"})
        monkeypatch.setattr(services, "_port_free", lambda port: True)
        monkeypatch.setattr(services, "loaded_libraries", lambda pid: [])
        monkeypatch.setattr(services, "memory_nodes", lambda pid: {"pid": pid})

        env = Environment({
            "repo": str(tmp_path),
            "serve_python": sys.executable,
            "serve_env": {},
            "bundle_root": str(tmp_path),
            "runtime_root": str(tmp_path),
            "worker": "worker",
            "ports": {"candidate": 18080, "reference": 18081},
        })
        model = {
            "model": "demo",
            "catalog_profile": "demo",
            "operation": "generate",
            "candidate": {"bundle": "demo.bundle", "precision": "fp16"},
            "reference": {},
        }
        with pytest.raises(KeyboardInterrupt):
            with services.serving(env, model, "trtmc", tmp_path / "srv"):
                monkeypatch.setattr(signal, "signal", _sigint_on_first_install)
        assert fired_srv[0] is True
        assert child.poll() is not None, "server child must be stopped even when SIGINT hits during handler setup"
    finally:
        monkeypatch.setattr(signal, "signal", real_signal)
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2.0)

    # 2. Client reaper: inject real SIGINT on the first signal.signal(SIGINT, ...) call inside _reap_client_tree().
    client = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    fired_cli = [False]
    verified = [False]

    def _sigint_on_client_install(sig, handler):
        if sig == signal.SIGINT and not fired_cli[0]:
            fired_cli[0] = True
            os.kill(os.getpid(), signal.SIGINT)
        return real_signal(sig, handler)

    try:
        monkeypatch.setattr(signal, "signal", _sigint_on_client_install)
        with pytest.raises(KeyboardInterrupt):
            aiperf_runner._reap_client_tree(
                client.pid,
                marker="sol-r2-client",
                root_start=services._pid_starttime(client.pid),
                process=client,
                on_verified=lambda: verified.__setitem__(0, True),
            )
        assert fired_cli[0] is True
        assert verified[0] is True
        assert client.poll() is not None, "client child must be reaped even when SIGINT hits during handler setup"
    finally:
        monkeypatch.setattr(signal, "signal", real_signal)
        if client.poll() is None:
            client.kill()
            client.wait(timeout=2.0)


def test_sol_r2_p1_sigint_after_ledger_lock_acquire_never_deadlocks_supersede(tmp_path):
    """Sol R2 P1-2: Real SIGINT delivered immediately after Lock.acquire() releases the ledger lock cleanly
    so supersede() in first_native() never deadlocks."""
    sess = execution.Session(
        out=tmp_path,
        measurement={"concurrency": 1},
        gpu_probe=lambda: 0.0,
        work_evidence=lambda obs: obs,
        same_work=lambda a, b: a == b,
    )
    real_lock = sess._lock
    fired = [False]

    class _SigintAfterAcquireLock:
        def acquire(self, *args, **kwargs):
            got = real_lock.acquire(*args, **kwargs)
            if got and not fired[0]:
                fired[0] = True
                os.kill(os.getpid(), signal.SIGINT)
            return got

        def release(self):
            return real_lock.release()

        def locked(self):
            return real_lock.locked()

    sess._lock = _SigintAfterAcquireLock()  # type: ignore[assignment]

    class _FakeRun:
        directory = tmp_path / "run"
        exit_code = 0

        def conversation_indices(self, **kwargs):
            return {}

        def ledger_records(self, **kwargs):
            return []

    meta = {
        "name": "suite",
        "role": "quality",
        "identity": {"side": "reference", "precision": "fp16", "timing_scope": "task-call-wall", "concurrency": 1},
        "gpu_busy_percent": 0.0,
        "warmup": 0,
    }
    with execution.session(sess):
        with pytest.raises(KeyboardInterrupt):
            sess.record(_FakeRun(), meta, deadline=time.monotonic() + 5.0, strict_deadline=True)
        assert fired[0] is True
        assert not real_lock.locked(), "ledger lock must be released when SIGINT fires right after acquire()"
        # supersede() must acquire and complete immediately without deadlocking.
        execution.supersede(0)
        assert not real_lock.locked()


def test_sol_r2_p2_failed_cli_with_partial_shard_and_no_marker_returns_exit_code_not_timeout(tmp_path):
    """Sol R2 P2-3: A failed CLI (exit 2) that writes a partial shard without READY_MARKER returns
    AiperfRun(exit_code=2) promptly instead of timing out waiting for READY_MARKER."""
    out = tmp_path / "failed_partial"
    row = {"status": 200, "metadata": {"benchmark_phase": "profiling", "x_request_id": "x1"}, "responses": []}
    cli = (
        f"import json, pathlib, sys; d = pathlib.Path({str(out)!r}); "
        "(d / 'raw_records').mkdir(parents=True, exist_ok=True); "
        f"(d / 'raw_records' / 's0.jsonl').write_text({(json.dumps(row) + chr(10))!r}); "
        "sys.exit(2)"
    )
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    t0 = time.monotonic()
    run = aiperf_runner.run_aiperf(
        env,
        out,
        [],
        command_prefix=[sys.executable, "-c", cli],
        timeout_s=2.0,
        poll_interval_s=0.05,
    )
    elapsed = time.monotonic() - t0
    assert run.exit_code == 2
    assert elapsed < 1.5, f"failed CLI with partial shard should settle fast, took {elapsed:.2f}s"


def test_sol_r2_p2_distinct_8192_char_inputs_differing_at_offset_2500_select_both_probes():
    """Sol R2 P2-4: Two 8,192-char inputs differing only at offset 2,500 (unsampled middle band)
    must still be detected as distinct via exact comparison instead of replaying the first input."""
    text_a = "A" * 8192
    text_b = ("A" * 2500) + "B" + ("A" * (8192 - 2501))
    assert len(text_a) == len(text_b) == 8192
    # Confirm sampled keys actually collide on this pair.
    req_a = {"prompt": text_a}
    req_b = {"prompt": text_b}
    assert absolute._probe_payload_key("/v1/tasks/probe", {"request": req_a}) == absolute._probe_payload_key(
        "/v1/tasks/probe", {"request": req_b}
    )
    picked_reqs = absolute._pick_two_requests([req_a, req_b])
    assert len(picked_reqs) == 2
    assert picked_reqs[0]["prompt"] != picked_reqs[1]["prompt"]

    cands = [
        ("/v1/completions", {"model": "trtmc", "prompt": text_a, "max_tokens": 1}),
        ("/v1/completions", {"model": "trtmc", "prompt": text_b, "max_tokens": 1}),
    ]
    picked_probes = absolute._pick_two_probes(cands, prefer_shortest_first=True)
    assert len(picked_probes) == 2
    assert picked_probes[0][1]["prompt"] != picked_probes[1][1]["prompt"]


def test_sol_r2_p2_strict_ledger_timeout_before_commit_runs_best_effort_recovery(tmp_path, monkeypatch):
    """Sol R2 P2-5: TimeoutError during strict ledger parsing before committing a batch triggers bounded
    best-effort evidence capture, whereas a post-commit TimeoutError does not double-record."""
    out = tmp_path / "strict_timeout"
    row = {
        "status": 200,
        "metadata": {"conversation_id": "0", "benchmark_phase": "profiling", "x_request_id": "r1"},
        "payload": {"request": {"prompt": "hi"}},
        "responses": [{"text": json.dumps({"text": "ok", "trtmc_timing": {"model_call_ms": 5.0}})}],
    }
    cli = (
        f"import json, pathlib; d = pathlib.Path({str(out)!r}); d.mkdir(parents=True, exist_ok=True); "
        f"(d / {aiperf_runner.RAW_EXPORT!r}).write_text({(json.dumps(row) + chr(10))!r}); "
        f"(d / {aiperf_runner.READY_MARKER!r}).write_text('{{}}')"
    )
    sess = execution.Session(
        out=tmp_path / "ledger",
        measurement={"concurrency": 1},
        gpu_probe=lambda: 0.0,
        work_evidence=lambda obs: obs,
        same_work=lambda a, b: a == b,
    )
    real_record = execution.record
    calls: list[bool] = []

    def _timeout_on_strict(run, metadata, *, deadline=None, strict_deadline=False):
        calls.append(strict_deadline)
        if strict_deadline:
            raise TimeoutError("simulated strict parse timeout before commit")
        return real_record(run, metadata, deadline=deadline, strict_deadline=strict_deadline)

    monkeypatch.setattr(execution, "record", _timeout_on_strict)
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    with execution.session(sess), execution.service(
        {"side": "reference", "precision": "fp16", "timing_scope": "task-call-wall", "concurrency": 1}
    ), execution.workload("suite", "quality"):
        with pytest.raises(subprocess.TimeoutExpired):
            aiperf_runner.run_aiperf(
                env,
                out,
                [],
                command_prefix=[sys.executable, "-c", cli],
                timeout_s=5.0,
                poll_interval_s=0.05,
            )
    assert calls == [True, False], "strict timeout before commit must invoke best-effort recovery"
    assert len(sess.batches) == 1 and len(sess.batches[0]["records"]) == 1


def test_sol_r2_p2_huge_inputs_json_never_starves_raw_row_abort_capture(tmp_path):
    """Sol R2 P2-6: Slow/huge inputs.json indexing gets a bounded sub-slice and never starves raw row
    recovery during best-effort abort capture."""
    run_dir = tmp_path / "run_big_inputs"
    run_dir.mkdir()
    row = {
        "status": 200,
        "metadata": {"conversation_id": "conv-0", "benchmark_phase": "profiling", "x_request_id": "x1"},
        "payload": {"request": {"prompt": "hello"}},
        "responses": [{"text": json.dumps({"text": "world", "trtmc_timing": {"model_call_ms": 4.2}})}],
    }
    (run_dir / aiperf_runner.RAW_EXPORT).write_text(json.dumps(row) + "\n")

    class _SlowIndexRun(aiperf_runner.AiperfRun):
        def conversation_indices(self, *, deadline=None, strict_deadline=False):
            # Simulate a huge 278 MiB inputs.json that burns its entire allocated indexing deadline.
            if deadline is not None:
                while time.monotonic() < deadline:
                    time.sleep(0.005)
            return {}

    sess = execution.Session(
        out=tmp_path / "ledger_big",
        measurement={"concurrency": 1},
        gpu_probe=lambda: 0.0,
        work_evidence=lambda obs: obs,
        same_work=lambda a, b: a == b,
    )
    meta = {
        "name": "suite",
        "role": "quality",
        "identity": {"side": "reference", "precision": "fp16", "timing_scope": "task-call-wall", "concurrency": 1},
        "gpu_busy_percent": 0.0,
        "warmup": 0,
    }
    run = _SlowIndexRun(run_dir, -1, ["aiperf"])
    sess.record(run, meta, deadline=time.monotonic() + 0.25, strict_deadline=False)
    assert len(sess.batches) == 1
    assert len(sess.batches[0]["records"]) == 1, "raw row must still be saved even when input indexing exhausts its slice"
    assert sess.batches[0]["records"][0]["sample_id"] == "conv-0"


def test_sol_r3_p1_real_sigint_before_teardown_guard_still_stops_server_and_client(tmp_path, monkeypatch):
    """Sol R3 P1-1: A real SIGINT delivered right as serve() or _reap_client_tree() enters teardown
    (before the teardown SIGINT deferral handler is installed) must never leak the supervised process
    or its subreaper."""
    # 1) Server teardown: deliver real SIGINT on entry to _teardown_served_process before signal.signal().
    repo = tmp_path / "repo"
    repo.mkdir()
    out = tmp_path / "srv"
    env = Environment({
        "repo": str(repo),
        "serve_python": sys.executable,
        "bundle_root": str(tmp_path),
        "runtime_root": str(tmp_path),
        "worker": str(tmp_path / "worker"),
        "ports": {"candidate": 18081, "reference": 18082},
    })
    model = {
        "model": "demo",
        "catalog_profile": "demo",
        "operation": "generate",
        "candidate": {"precision": "fp16", "bundle": "bundle"},
        "reference": {"precision": "fp32", "model": "demo"},
    }
    spawned: list[Any] = []
    real_spawn = services._spawn_supervised

    def _capture_spawn(cmd, **kw):
        proc = real_spawn([sys.executable, "-c", "import time; time.sleep(60)"], **kw)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(services, "_spawn_supervised", _capture_spawn)
    monkeypatch.setattr(services, "_wait_ready", lambda proc, url, d: {"backend": "trtmc", "timing_scope": "task-call-wall"})
    monkeypatch.setattr(services, "_port_free", lambda _port: True)
    monkeypatch.setattr(services, "loaded_libraries", lambda _pid: {})

    fired_srv = {"done": False}
    prev_trace = sys.gettrace()

    def _srv_tracer(frame, event, _arg):
        if event == "call" and frame.f_code.co_name == "_teardown_served_process" and not fired_srv["done"]:
            fired_srv["done"] = True
            os.kill(os.getpid(), signal.SIGINT)
        return None

    sys.settrace(_srv_tracer)
    try:
        with pytest.raises(KeyboardInterrupt):
            with services.serving(env, model, "trtmc", out, _register_execution_service=False):
                pass
    finally:
        sys.settrace(prev_trace)

    assert fired_srv["done"]
    assert len(spawned) == 1
    srv_proc = spawned[0]
    assert services._pid_starttime(srv_proc.pid) is None, "supervised server must be dead after pre-guard SIGINT"
    reaper_pid = getattr(srv_proc, "reaper_pid", None)
    if reaper_pid is not None:
        assert services._pid_starttime(reaper_pid) is None, "server subreaper must be dead after pre-guard SIGINT"

    # 2a) Client teardown via run_aiperf(): deliver real SIGINT on entry to _reap_client_tree (before its guard).
    monkeypatch.undo()
    cli_env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    pid_file = tmp_path / "worker.pid"
    out_cli = tmp_path / "cli_sigint"
    cli_script = (
        "import pathlib, subprocess, sys; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); "
        "sys.exit(2)"
    )
    fired_cli_run = {"done": False}

    def _cli_run_tracer(frame, event, _arg):
        if event == "call" and frame.f_code.co_name == "_reap_client_tree" and not fired_cli_run["done"]:
            fired_cli_run["done"] = True
            os.kill(os.getpid(), signal.SIGINT)
        return None

    sys.settrace(_cli_run_tracer)
    try:
        with pytest.raises(KeyboardInterrupt):
            aiperf_runner.run_aiperf(
                cli_env,
                out_cli,
                [],
                command_prefix=[sys.executable, "-c", cli_script],
                timeout_s=10.0,
                poll_interval_s=0.05,
            )
    finally:
        sys.settrace(prev_trace)

    assert fired_cli_run["done"]
    worker_pid = int(pid_file.read_text().strip())
    assert services._pid_starttime(worker_pid) is None, "detached client worker must be dead after pre-guard SIGINT"

    # 2b) Direct _reap_client_tree() call: deliver real SIGINT on entry to _reap_client_tree_guarded.
    marker = "sol-r3-client-pre-guard"
    client_proc = services._spawn_supervised(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, services.SERVER_INSTANCE_ENV: marker},
    )
    client_reaper = getattr(client_proc, "reaper_pid", None)
    fired_cli = {"done": False}

    def _cli_tracer(frame, event, _arg):
        if event == "call" and frame.f_code.co_name == "_reap_client_tree_guarded" and not fired_cli["done"]:
            fired_cli["done"] = True
            os.kill(os.getpid(), signal.SIGINT)
        return None

    sys.settrace(_cli_tracer)
    try:
        with pytest.raises(KeyboardInterrupt):
            aiperf_runner._reap_client_tree(
                client_proc.pid,
                marker=marker,
                root_start=getattr(client_proc, "root_start", None),
                process=client_proc,
            )
    finally:
        sys.settrace(prev_trace)

    assert fired_cli["done"]
    assert services._pid_starttime(client_proc.pid) is None, "supervised client must be dead after pre-guard SIGINT"
    if client_reaper is not None:
        assert services._pid_starttime(client_reaper) is None, "client subreaper must be dead after pre-guard SIGINT"


def test_sol_r3_p1_real_sigint_immediately_before_ledger_lock_release_never_deadlocks_supersede(tmp_path):
    """Sol R3 P1-2: A real SIGINT delivered immediately before _lock.release() inside Session._hold_lock()
    must still release the lock cleanly so subsequent execution.supersede() completes without deadlocking."""
    ledger_dir = tmp_path / "ledger_sigint_release"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    sess = execution.Session(
        out=ledger_dir,
        measurement={"concurrency": 1},
        gpu_probe=lambda: 0.0,
        work_evidence=lambda obs: obs,
        same_work=lambda a, b: a == b,
    )
    sess.batches.append({"batch_id": 0, "records": []})

    import inspect

    lines, start_lineno = inspect.getsourcelines(execution.Session._hold_lock)
    release_linenos = [start_lineno + idx for idx, line in enumerate(lines) if "self._lock.release()" in line]
    assert release_linenos
    target_lineno = release_linenos[0]

    fired = {"done": False}
    prev_trace = sys.gettrace()

    def _tracer(frame, event, _arg):
        if event == "line" and frame.f_code.co_name == "_hold_lock" and frame.f_lineno == target_lineno and not fired["done"]:
            fired["done"] = True
            os.kill(os.getpid(), signal.SIGINT)
        return _tracer

    with execution.session(sess):
        sys.settrace(_tracer)
        try:
            with pytest.raises(KeyboardInterrupt):
                with sess._hold_lock(deadline=time.monotonic() + 2.0):
                    pass
        finally:
            sys.settrace(prev_trace)

        assert fired["done"]
        assert not sess._lock.locked(), "ledger lock must be released even when real SIGINT hits before release()"
        execution.supersede(0)
        assert sess.batches[0]["superseded"] is True


def test_sol_r3_p2_strict_append_rollback_timeout_sets_committed_false_and_recovers_row(tmp_path, monkeypatch):
    """Sol R3 P2-3: When _append_line_bounded times out and rolls back ('rolled_back'), Session.record must
    set err.committed = False so run_aiperf's best-effort abort recovery still records the readable raw row."""
    out = tmp_path / "rollback_recover"
    row = {
        "status": 200,
        "metadata": {"conversation_id": "0", "benchmark_phase": "profiling", "x_request_id": "r1"},
        "payload": {"request": {"prompt": "hi"}},
        "responses": [{"text": json.dumps({"text": "ok", "trtmc_timing": {"model_call_ms": 3.0}})}],
    }
    cli = (
        f"import json, pathlib; d = pathlib.Path({str(out)!r}); d.mkdir(parents=True, exist_ok=True); "
        f"(d / {aiperf_runner.RAW_EXPORT!r}).write_text({(json.dumps(row) + chr(10))!r}); "
        f"(d / {aiperf_runner.READY_MARKER!r}).write_text('{{}}')"
    )
    sess = execution.Session(
        out=tmp_path / "ledger_rb",
        measurement={"concurrency": 1},
        gpu_probe=lambda: 0.0,
        work_evidence=lambda obs: obs,
        same_work=lambda a, b: a == b,
    )
    real_append = execution._append_line_bounded
    append_calls = {"n": 0}

    def _rollback_first_strict(path, line, *, deadline=None, strict_deadline=False, on_committed=None):
        append_calls["n"] += 1
        if strict_deadline and append_calls["n"] == 1:
            return "rolled_back", True
        return real_append(path, line, deadline=deadline, strict_deadline=strict_deadline, on_committed=on_committed)

    monkeypatch.setattr(execution, "_append_line_bounded", _rollback_first_strict)
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    with execution.session(sess), execution.service(
        {"side": "reference", "precision": "fp16", "timing_scope": "task-call-wall", "concurrency": 1}
    ), execution.workload("suite", "quality"):
        with pytest.raises(subprocess.TimeoutExpired):
            aiperf_runner.run_aiperf(
                env,
                out,
                [],
                command_prefix=[sys.executable, "-c", cli],
                timeout_s=5.0,
                poll_interval_s=0.05,
            )
    assert append_calls["n"] == 2
    assert len(sess.batches) == 1 and len(sess.batches[0]["records"]) == 1


def test_sol_r3_p2_failed_cli_waits_for_live_detached_exporter_first_write(tmp_path):
    """Sol R3 P2-4: When CLI exits non-zero (exit 2) while a detached exporter worker is still live and writes
    its first raw export row at 1.2s (within a 5s budget), _wait_ready must not kill the exporter early."""
    out = tmp_path / "delayed_exporter"
    row = {
        "status": 200,
        "metadata": {"conversation_id": "0", "benchmark_phase": "profiling", "x_request_id": "r1"},
        "payload": {"request": {"prompt": "delayed"}},
        "responses": [{"text": json.dumps({"text": "flushed", "trtmc_timing": {"model_call_ms": 2.0}})}],
    }
    worker_code = (
        f"import json, pathlib, time; time.sleep(1.2); "
        f"d = pathlib.Path({str(out)!r}); d.mkdir(parents=True, exist_ok=True); "
        f"(d / {aiperf_runner.RAW_EXPORT!r}).write_text({(json.dumps(row) + chr(10))!r})"
    )
    cli_code = (
        f"import subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {worker_code!r}], start_new_session=True); "
        f"sys.exit(2)"
    )
    env = Environment({"aiperf": sys.executable, "hf_datasets_cache": str(tmp_path / "cache")})
    run = aiperf_runner.run_aiperf(
        env,
        out,
        [],
        command_prefix=[sys.executable, "-c", cli_code],
        timeout_s=5.0,
        poll_interval_s=0.05,
    )
    assert run.exit_code == 2
    assert (out / aiperf_runner.RAW_EXPORT).exists(), "detached exporter must finish writing its row before teardown"
    assert len(run.raw_records()) == 1


def test_sol_r3_p2_reordered_large_json_mapping_does_not_displace_distinct_probe():
    """Sol R3 P2-5: Two semantically identical 65-key mappings with different key insertion orders must hash
    identically and be deduplicated so a third distinct request is selected as the second compile probe."""
    keys = [f"k{i:03d}" for i in range(65)]
    map_a = {k: i for i, k in enumerate(keys)}
    map_b = {k: i for i, k in reversed(list(enumerate(keys)))}
    map_c = {**map_a, "k000": 999}
    candidates = [
        ("/v1/tasks/generate", {"request": {"prompt": "same", "meta": map_a}}),
        ("/v1/tasks/generate", {"request": {"prompt": "same", "meta": map_b}}),
        ("/v1/tasks/generate", {"request": {"prompt": "different", "meta": map_c}}),
    ]
    picked = absolute._pick_two_probes(candidates)
    assert len(picked) == 2
    prompts = [p[1]["request"]["prompt"] for p in picked]
    assert prompts == ["same", "different"]


def test_sol_r4_p1_serving_replicas_sigint_registration_and_exit_does_not_leak(tmp_path):
    """Sol R4 P1-1: Real SIGINT at first_cm registration or right before cm.__exit__ must still stop the
    supervised server and its subreaper before KeyboardInterrupt reaches the caller."""
    import inspect
    from unittest.mock import patch

    fn = services.serving_replicas.__wrapped__
    source, start = inspect.getsourcelines(fn)

    for fragment in ("entered.append(first_cm)", "cm.__exit__(*exc_info)"):
        target = start + next(i for i, line in enumerate(source) if fragment in line)
        seen = False
        processes = []
        spawn = services._spawn_supervised

        def capture(_command, **kwargs):
            proc = spawn([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
            processes.append(proc)
            return proc

        def trace(frame, event, _arg):
            nonlocal seen
            if frame.f_code is fn.__code__ and event == "line" and frame.f_lineno == target and not seen:
                seen = True
                os.kill(os.getpid(), signal.SIGINT)
            return trace

        env = Environment({
            "repo": str(tmp_path), "serve_python": sys.executable, "bundle_root": str(tmp_path),
            "runtime_root": str(tmp_path), "worker": str(tmp_path / "worker"), "ports": {"candidate": 18081},
        })
        model = {
            "model": "demo", "catalog_profile": "demo", "operation": "generate",
            "candidate": {"precision": "fp16", "bundle": "bundle"},
            "reference": {"precision": "fp32", "model": "demo"},
        }
        with patch.multiple(
            services, _spawn_supervised=capture, _port_free=lambda _: True,
            _wait_ready=lambda *args: {"backend": "trtmc"}, loaded_libraries=lambda _: [],
            gpu_memory_mib=lambda: None, STOP_S=0.1, FORCE_STOP_S=0.25,
        ):
            previous = sys.gettrace()
            caught = None
            try:
                sys.settrace(trace)
                with services.serving_replicas(env, model, "trtmc", tmp_path / f"out_{target}", count=1):
                    pass
            except KeyboardInterrupt as err:
                caught = err
            finally:
                sys.settrace(previous)
        try:
            assert seen and caught is not None and len(processes) == 1
            proc = processes[0]
            assert services._pid_starttime(proc.pid) is None, f"server leaked at {fragment}"
            assert services._pid_starttime(proc.reaper_pid) is None, f"subreaper leaked at {fragment}"
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2)
                proc.close_reaper(wait_s=0.5)


def test_sol_r4_p1_deferred_sigint_not_swallowed_by_ledger_timeout_in_first_native(tmp_path):
    """Sol R4 P1-2: Real SIGINT deferred during a ledger write that subsequently times out must raise
    KeyboardInterrupt and prevent first_native() from starting eager fallback."""
    from unittest.mock import patch

    out = tmp_path / "out"
    sess = execution.Session(tmp_path / "ledger", {}, lambda: 0, lambda v: v, lambda a, b: a == b)
    row = {
        "status": 200, "metadata": {"benchmark_phase": "profiling", "conversation_id": "0"},
        "payload": {"request": {}}, "responses": [{"text": '{"trtmc_timing": {"model_call_ms": 1}}'}],
    }
    cli = (
        f"import pathlib; p=pathlib.Path({str(out)!r});"
        f"(p/{aiperf_runner.RAW_EXPORT!r}).write_text({(json.dumps(row) + chr(10))!r});"
        f"(p/{aiperf_runner.READY_MARKER!r}).touch()"
    )
    written = False
    eager_started = False
    real_write = os.write

    def fake_write(fd, data):
        nonlocal written
        if not written and os.readlink(f"/proc/self/fd/{fd}").endswith("/execution.jsonl"):
            written = True
            res = real_write(fd, data[:18])
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.55)
            return res
        return real_write(fd, data)

    def attempt(native):
        nonlocal eager_started
        if native.mode == "eager":
            eager_started = True
            return "ok"
        return aiperf_runner.run_aiperf(
            Environment({"hf_datasets_cache": str(tmp_path)}), out, [],
            command_prefix=[sys.executable, "-c", cli], timeout_s=0.45,
        )

    with execution.session(sess), execution.workload("work", "quality"), patch.object(os, "write", fake_write):
        with pytest.raises(KeyboardInterrupt):
            runner.first_native({"mode": "compile"}, attempt, precisions=["fp16"])
    assert written
    assert not eager_started
    assert not sess._lock.locked()


def test_sol_r4_p2_empty_merged_placeholder_does_not_hide_active_shard_growth(tmp_path):
    """Sol R4 P2-3: A zero-byte merged export placeholder must not hide growth in detached worker shards."""
    out = tmp_path / "out"
    worker = (
        f"import json, pathlib, time\n"
        f"out = pathlib.Path({str(out)!r})\n"
        f"(out / 'raw_records').mkdir()\n"
        f"with (out / 'raw_records/worker.jsonl').open('w', buffering=1) as f:\n"
        f"    for i in range(12):\n"
        f"        f.write(json.dumps({{'status': 200, 'metadata': {{'benchmark_phase': 'profiling', 'x_request_id': str(i)}}}}) + '\\n')\n"
        f"        time.sleep(0.2)\n"
    )
    cli = (
        f"import pathlib, subprocess, sys\n"
        f"(pathlib.Path({str(out)!r}) / {aiperf_runner.RAW_EXPORT!r}).touch()\n"
        f"subprocess.Popen([sys.executable, '-c', {worker!r}], start_new_session=True)\n"
        f"sys.exit(2)\n"
    )
    run = aiperf_runner.run_aiperf(
        Environment({"hf_datasets_cache": str(tmp_path)}), out, [],
        command_prefix=[sys.executable, "-c", cli], timeout_s=8.0, poll_interval_s=0.05,
    )
    assert run.exit_code == 2
    assert len(run.raw_records()) == 12


def test_sol_r4_p2_large_first_shard_does_not_starve_small_shard_abort_recovery(tmp_path):
    """Sol R4 P2-4: Abort recovery must recover complete rows from smaller shards before a huge multi-MB
    shard exhausts the raw-record reading budget."""
    out = tmp_path / "out"
    shards = out / "raw_records"
    shards.mkdir(parents=True)
    with (shards / "a-large.jsonl").open("wb") as f:
        f.write(b'{"status":200,"metadata":{"benchmark_phase":"profiling","conversation_id":"0"},"payload":{"request":{"array":[')
        block = b'{"n":1},' * 65536
        for _ in range(16):
            f.write(block)
        f.write(b'{"n":1}]}},"responses":[]}\n')
    (shards / "z-short.jsonl").write_text(
        json.dumps({"status": 200, "metadata": {"benchmark_phase": "profiling", "conversation_id": "1"}, "responses": []}) + "\n"
    )
    sess = execution.Session(tmp_path / "ledger", {}, lambda: 0, lambda v: v, lambda a, b: a == b)
    run = aiperf_runner.AiperfRun(out, -1, [])
    meta = {"identity": {"side": "reference"}, "name": "a", "role": "quality", "gpu_busy_percent": 0, "warmup": 0}
    sess.record(run, meta, deadline=time.monotonic() + 0.25, strict_deadline=False)
    recovered_ids = [r["sample_id"] for r in sess.batches[-1]["records"]]
    assert "1" in recovered_ids


def test_sol_r4_p2_eager_cold_probe_and_default_settle_preserve_main_timeouts(tmp_path):
    """Sol R4 P2-5: Non-compile eager probes and settle_timeout must not shrink timeouts below github/main."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from unittest.mock import patch

    model = {"operation": "generate", "catalog_profile": "demo"}
    assert absolute.settle_timeout(Environment({}), model, mode="eager") == absolute.run_timeout(Environment({}), model) == 12 * 3600
    assert absolute.settle_timeout(Environment({"deadlines": {"demo": 1200}}), model, mode="eager") == 1200.0
    assert absolute.settle_timeout(Environment({}), model, mode="compile") == absolute.COMPILE_REQUEST_TIMEOUT_S

    seen_timeouts: list[float] = []

    @contextmanager
    def fake_serving(*args, **kwargs):
        yield {"url": "http://127.0.0.1:1", "mode": "eager", "info": {}}

    def fake_probe(_service, _op, _request, timeout_s=3600):
        seen_timeouts.append(timeout_s)
        if timeout_s < 61:
            raise TimeoutError("cold eager probe needs 61 seconds")

    suite = SimpleNamespace(name="one", samples=[{"request": {}}])
    with patch.multiple(runner, serving=fake_serving, probe=fake_probe, _perf_run=lambda *a, **kw: (None, {"p50_ms": 7})):
        res = runner._time_reference(
            Environment({"deadlines": {"demo": 60}}), model,
            {"measurement": {}, "aggregation": {}}, [suite], sys.executable, "eager", "fp16", tmp_path,
        )
    assert "one" in res
    assert seen_timeouts == [3600]


def test_pr_3985_review_fixes_probe_cap_unterminated_jsonl_and_streamed_key_seek(tmp_path):
    """CodeRabbit review fixes: suite probe caps max_new_tokens, live poll leaves unterminated JSONL pending,
    and interleaved large JSON key chunk readers seek back to their own file offset."""
    from types import SimpleNamespace
    import io

    # 1. Suite probe caps max_new_tokens on a copy without mutating the suite request.
    orig_req = {"prompt": "Hello world", "max_new_tokens": 256}
    suite = SimpleNamespace(name="gen", samples=[{"request": orig_req}])
    probes = absolute.select_suite_compile_probes({"operation": "generate"}, suite, {"url": "http://127.0.0.1:1"})
    assert probes[0][1]["request"]["max_new_tokens"] == absolute.COMPILE_PROBE_MAX_TOKENS
    assert orig_req["max_new_tokens"] == 256

    # 2. Live poll (strict_malformed=False) does not advance past an unterminated JSONL line;
    # if a second JSON object is appended without a newline, final strict scan rejects the malformed line.
    export = tmp_path / "profile_export_aiperf.jsonl"
    export.write_bytes(b'{"status": 200}')
    entries, new_offset, reached_eof, ok, _, _ = aiperf_runner._iter_jsonl_summaries_resumable(
        export, start_offset=0, want_fields=("status",), strict_malformed=False
    )
    assert entries == [] and new_offset == 0 and reached_eof and ok
    with export.open("ab") as f:
        f.write(b'{"status": 200}\n')
    _, _, _, ok_final, _, _ = aiperf_runner._iter_jsonl_summaries_resumable(
        export, start_offset=new_offset, want_fields=("status",), strict_malformed=True
    )
    assert ok_final is False

    # 3. Interleaved _iter_unescaped_json_string_chunks readers sharing one file handle preserve independent positions.
    prefix = b"a" * 70000
    payload = b'"' + prefix + b'1" "' + prefix + b'2"'
    s1, e1 = 0, len(prefix) + 3
    s2, e2 = e1 + 1, len(payload)
    buf = io.BytesIO(payload)
    g1 = aiperf_runner._iter_unescaped_json_string_chunks(buf, s1, e1)
    g2 = aiperf_runner._iter_unescaped_json_string_chunks(buf, s2, e2)
    out1, out2 = bytearray(), bytearray()
    while True:
        c1 = next(g1, None)
        c2 = next(g2, None)
        if c1 is None and c2 is None:
            break
        if c1 is not None:
            out1.extend(c1[0])
        if c2 is not None:
            out2.extend(c2[0])
    assert bytes(out1) == prefix + b"1"
    assert bytes(out2) == prefix + b"2"
