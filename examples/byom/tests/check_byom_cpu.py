#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU CTest for out-of-tree BYOM example against a relocated installed prefix."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


def _require(condition: bool, message: object) -> None:
    if not condition:
        raise RuntimeError(str(message))


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if check and result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
    return result


def _chmod_tree(root: Path, writable: bool) -> None:
    if not root.exists():
        return
    for current, dirs, files in os.walk(root, topdown=writable):
        cur = Path(current)
        if writable:
            cur.chmod(cur.stat().st_mode | stat.S_IWUSR)
        for name in files:
            fp = cur / name
            if not fp.is_symlink():
                fp.chmod((fp.stat().st_mode | stat.S_IWUSR) if writable else (fp.stat().st_mode & ~0o222))
        if not writable:
            for name in dirs:
                dp = cur / name
                if not dp.is_symlink():
                    dp.chmod(dp.stat().st_mode & ~0o222)
    root.chmod((root.stat().st_mode | stat.S_IWUSR) if writable else (root.stat().st_mode & ~0o222))


def _check_rpath(binary: Path, expected: list[str]) -> None:
    entries: list[str] = []
    for line in _run(["readelf", "-d", str(binary)]).stdout.splitlines():
        if "(RPATH)" in line or "(RUNPATH)" in line:
            match = re.search(r"\[([^\]]*)\]", line)
            _require(match is not None, f"Unparseable RPATH/RUNPATH in {binary}: {line}")
            entries.extend(match.group(1).split(":"))
    _require(entries == expected, f"Expected RPATH {expected!r} on {binary}, got {entries!r}")


def _write_bundle(
    destination: Path, *, task: str = "series_to_point_forecast", plan: bytes | None = b"FAKE_PLAN"
) -> Path:
    from tensorrt_model_connect import BundleWriter

    writer = BundleWriter(destination)
    writer.set_header(family="private_forecast", task=task, backend="trt")
    if plan is not None:
        writer.add_bytes("engine.plan", plan)
    writer.finish()
    return destination


def _run_app(app: Path, bundle: Path, input_f32: Path, runtime_root: Path) -> tuple[int, int, str]:
    result = _run(
        [str(app), "--bundle", str(bundle), "--input", str(input_f32), "--runtime-root", str(runtime_root)],
        check=False,
    )
    match = re.search(r"trtmc_status=(\d+)", result.stderr)
    return result.returncode, int(match.group(1)) if match else -1, result.stderr


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--fake-trt-backend", type=Path, required=True)
    args = parser.parse_args()

    sys.path[:0] = [str(args.source_dir / "core/builder"), str(args.source_dir)]
    tmp_root = Path(tempfile.mkdtemp(prefix="trtmc_byom_cpu_"))
    relocated_prefix = tmp_root / "relocated_readonly_prefix"
    try:
        initial_prefix = tmp_root / "initial_install_prefix"
        for component in ("sdk", "runtime"):
            _run(
                [
                    "cmake",
                    "--install",
                    str(args.build_dir),
                    "--component",
                    component,
                    "--prefix",
                    str(initial_prefix),
                ]
            )
        shutil.move(str(initial_prefix), str(relocated_prefix))
        _chmod_tree(relocated_prefix, writable=False)

        out_of_tree = tmp_root / "customer_byom"
        shutil.copytree(
            args.source_dir / "examples/byom",
            out_of_tree,
            ignore=shutil.ignore_patterns("tests", "__pycache__"),
        )

        # 1) Build out-of-tree plugin + app and stage runtime closure.
        byom_build = tmp_root / "customer_build"
        deploy_dir = tmp_root / "deploy"
        _run(
            [
                "cmake",
                "-S",
                str(out_of_tree),
                "-B",
                str(byom_build),
                f"-DCMAKE_PREFIX_PATH={relocated_prefix}",
                f"-DBYOM_DEPLOY_DIR={deploy_dir}",
            ]
        )
        _run(["cmake", "--build", str(byom_build), "--target", "stage_runtime", "-j"])

        # 2) Build standalone app/ without CUDA Toolkit.
        app_build = tmp_root / "customer_app_only_build"
        _run(
            [
                "cmake",
                "-S",
                str(out_of_tree / "app"),
                "-B",
                str(app_build),
                f"-DCMAKE_PREFIX_PATH={relocated_prefix}",
                "-DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=TRUE",
            ]
        )
        _run(["cmake", "--build", str(app_build), "-j"])

        # 3) Check staged artifacts, dynamic plugin exports, and relative RPATHs.
        staged_app = deploy_dir / "bin/forecast_app"
        staged_plugin = deploy_dir / "lib/libtrtmc_model_private_forecast.so"
        required_libs = {
            "libtrtmc_model_private_forecast.so",
            "libtrtmc_c.so.1",
            "libtrtmc_core.so",
            "libtrtmc_runtime.so",
            "libtrtmc_backend_trt.so",
        }
        _require(staged_app.is_file() and not staged_app.is_symlink(), f"Bad app: {staged_app}")
        _check_rpath(staged_app, ["$ORIGIN/../lib"])

        exported = {
            line.split()[-1]
            for line in _run(["nm", "-D", "--defined-only", str(staged_plugin)]).stdout.splitlines()
            if line.strip()
        }
        _require(
            {"trtmc_create_family", "trtmc_family_runtime_version", "trtmc_family_id"} <= exported,
            f"Plugin missing exports: {sorted(exported)}",
        )

        actual_libs: set[str] = set()
        for entry in sorted((deploy_dir / "lib").iterdir()):
            _require(entry.is_file() and not entry.is_symlink(), f"Bad staged lib: {entry}")
            if entry.read_bytes()[:4] == b"\x7fELF":
                _check_rpath(entry, ["$ORIGIN"])
                actual_libs.add(entry.name)
        _require(actual_libs == required_libs, (sorted(required_libs), sorted(actual_libs)))

        # 4) Fixtures + Python --family-dir smoke check + NumPy verifier.
        fixtures_dir = tmp_root / "fixtures"
        _run([sys.executable, str(out_of_tree / "reference/generate_fixtures.py"), "--output-dir", str(fixtures_dir)])
        ckpt_dir = fixtures_dir / "checkpoint"
        input_f32 = fixtures_dir / "input.f32"

        from tensorrt_model_connect import build_cli

        rejected_out = tmp_root / "rejected.bundle"
        _require(build_cli.main(["build", str(ckpt_dir), "-o", str(rejected_out)]) == 2, "expected default discovery failure")
        try:
            build_cli.main(
                ["build", str(ckpt_dir), "--family-dir", str(out_of_tree / "private_forecast"), "--precision", "fp16", "-o", str(rejected_out)]
            )
            raise AssertionError("expected fp16 rejection")
        except ValueError as exc:
            _require("FP32" in str(exc), str(exc))
        _require(not rejected_out.exists(), "rejected build must not create output bundle")

        valid_json = tmp_root / "valid.json"
        valid_json.write_text(json.dumps({"shape": [3, 1], "values": [10.0, -3.0, 12.0], "horizon_steps": [1, 2, 3]}), encoding="utf-8")
        verify_cmd = [sys.executable, str(out_of_tree / "reference/verify_output.py"), "--checkpoint", str(ckpt_dir), "--input", str(input_f32), "--actual", str(valid_json)]
        report = json.loads(_run(verify_cmd).stdout)
        _require(report["max_abs_err"] == 0.0 and report["max_rel_err"] == 0.0, report)

        tampered_json = tmp_root / "tampered.json"
        tampered_json.write_text(json.dumps({"shape": [3, 1], "values": [10.0, -3.0, 13.0], "horizon_steps": [1, 2, 3]}), encoding="utf-8")
        _require(_run([*verify_cmd[:-1], str(tampered_json)], check=False).returncode == 1, "expected verifier failure")

        # 5) CPU synthetic bundle checks against isolated fake TRT backend.
        fake_rt = tmp_root / "cpu_fake_rt"
        fake_rt.mkdir()
        shutil.copy2(args.fake_trt_backend, fake_rt / "libtrtmc_backend_trt.so")
        shutil.copy2(staged_plugin, fake_rt / "libtrtmc_model_private_forecast.so")

        rc, status, stderr = _run_app(staged_app, _write_bundle(tmp_root / "wrong_task.bundle", task="text_continuation"), input_f32, fake_rt)
        _require(rc == 1 and status == 4 and "private_forecast only supports task" in stderr, (rc, status, stderr))

        rc, status, stderr = _run_app(staged_app, _write_bundle(tmp_root / "missing_plan.bundle", plan=None), input_f32, fake_rt)
        _require(rc == 1 and status == 2 and "engine.plan" in stderr, (rc, status, stderr))

        valid_bundle = _write_bundle(tmp_root / "valid.bundle")
        rc, status, stderr = _run_app(staged_app, valid_bundle, input_f32, fake_rt)
        _require(rc == 1 and status == 7 and "private_forecast failed to initialize TensorRT engine" in stderr, (rc, status, stderr))

        empty_rt = tmp_root / "empty_rt"
        empty_rt.mkdir()
        no_plugin_rt = tmp_root / "no_plugin_rt"
        no_plugin_rt.mkdir()
        shutil.copy2(args.fake_trt_backend, no_plugin_rt / "libtrtmc_backend_trt.so")
        for rt_dir in (empty_rt, no_plugin_rt):
            rc, status, stderr = _run_app(staged_app, valid_bundle, input_f32, rt_dir)
            _require(
                rc == 1
                and status == 7
                and "libtrtmc_backend_trt.so" in stderr
                and "libtrtmc_model_private_forecast.so" in stderr
                and "No fallback directory is searched." in stderr,
                (rt_dir.name, rc, status, stderr),
            )

        print("ALL BYOM OUT-OF-TREE CPU CHECKS PASSED")
        return 0
    finally:
        _chmod_tree(relocated_prefix, writable=True)
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
