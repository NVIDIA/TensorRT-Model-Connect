# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""World-model video parity (``world_model_parity``): both sides render each input with the same seed; every
TRTMC video must have the native frame count, move (mean change between frames at least MIN_MOTION_RATIO of
the native video's), and agree coarsely with the native video (PSNR and SSIM over sampled frames at least the
check's floors). Action-conditional fidelity is not covered."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

from . import diagnostics
from .config import Environment
from .generation import generate, generate_native
from .replay_parity import PIXEL_HELPERS
from .services import _serve_env
from .suites import build_suite

MIN_MOTION_RATIO = 0.25
SAMPLED_FRAMES = 5

SCRIPT = PIXEL_HELPERS + r"""
def motion(frames):
    picks = sorted({int(i) for i in np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).round()})
    if len(picks) < 2:
        return 0.0
    return float(np.mean([np.abs(frames[a].astype(np.float32) - frames[b].astype(np.float32)).mean()
                          for a, b in zip(picks, picks[1:])]))

rows = []
for candidate, native in items:
    c, n = media_frames(Path(candidate)), media_frames(Path(native))
    rows.append({"frames": [len(c), len(n)], "motion": [motion(c), motion(n)], "pixels": compare(c, n)})
print(json.dumps(rows))
"""


def run(environment: Environment, model: dict[str, Any], check: Mapping[str, Any], python: str,
        out: Path) -> dict[str, Any]:
    from .models import model_suite

    suite = build_suite(model_suite(check["suite"], model), environment)
    reuse = bool(check.get("reuse_outputs"))
    native, *_ = generate_native(environment, model, suite, python, out, "world-model", reuse=reuse)
    candidate = generate(environment, model, "trtmc", out / "world-model-candidate", suite, reuse=reuse)
    items = [(str(mine[0]), str(theirs[0])) for mine, theirs in zip(candidate, native)]
    completed = subprocess.run([str(environment["serve_python"]), "-c", SCRIPT, json.dumps(items), str(SAMPLED_FRAMES)],
                               capture_output=True, text=True, timeout=7200, env=_serve_env(environment))
    if completed.returncode:
        raise RuntimeError(f"video comparison failed: {completed.stderr[-400:]}")
    rows = json.loads(completed.stdout.strip().splitlines()[-1])
    floor_psnr, floor_ssim = float(check.get("min_psnr_db", 5.0)), float(check.get("min_ssim", 0.1))
    count = len(suite.samples)
    empty = [sample["sample_id"] for sample, row in zip(suite.samples, rows) if not all(row["frames"])]
    if len(rows) != count or empty:  # a video missing on either side is missing evidence, never a failure
        err_entry = {"suite": "world-model-parity", "source": "task", "benchmark": "video parity (frames, motion, PSNR/SSIM)",
                     "samples": count - len(empty), "expected_samples": count, "passed": None, "required_passes": count,
                     "status": "error", "reasons": [f"{len(empty) or count - len(rows)} of {count} videos have no frames on a side"],
                     "gate": {"min_psnr_db": floor_psnr, "min_ssim": floor_ssim, "min_motion_ratio": MIN_MOTION_RATIO}}

        def _record_world_model_error() -> None:
            err_acc = diagnostics.FailureAccumulator()
            err_controls: list[dict[str, Any]] = []
            for index, sample in enumerate(suite.samples):
                if index >= len(rows):
                    err_acc.add(
                        "missing_output",
                        lambda idx=index, smp=sample: {
                            "index": idx,
                            "sample_id": smp["sample_id"],
                            "explanation": "missing video comparison row",
                            "input_boundary": diagnostics.summarize_input(smp, idx),
                        },
                        fallback={"index": index, "sample_id": sample["sample_id"], "explanation": "missing video comparison row"},
                    )
                    continue
                row = rows[index]
                mine, theirs = row["frames"]
                pixels = row["pixels"] or {}
                if not all(row["frames"]):
                    if mine == 0 and theirs == 0:
                        reason, kind = "both candidate and native videos have 0 frames", "missing_output"
                    elif mine == 0:
                        reason, kind = f"0 frames, native {theirs}", "missing_output"
                    else:
                        reason, kind = f"native video has 0 frames (candidate {mine})", "missing_output"
                elif mine != theirs:
                    reason, kind = f"{mine} frames, native {theirs}", "tolerance_exceeded"
                elif row["motion"][1] > 0 and row["motion"][0] < MIN_MOTION_RATIO * row["motion"][1]:
                    reason, kind = f"frozen: motion {row['motion'][0]:.2f} vs native {row['motion'][1]:.2f}", "invalid_numeric"
                elif pixels.get("psnr", 0) < floor_psnr or pixels.get("ssim", 0) < floor_ssim:
                    reason, kind = f"PSNR {pixels.get('psnr', 0):.1f} dB / SSIM {pixels.get('ssim', 0):.3f} below the floor", "tolerance_exceeded"
                else:
                    reason, kind = None, "tolerance_exceeded"
                if reason:
                    err_acc.add(
                        kind,
                        lambda idx=index, smp=sample, rsn=reason, m=mine, t=theirs, r=row, px=pixels: {
                            "index": idx,
                            "sample_id": smp["sample_id"],
                            "explanation": rsn,
                            "input_boundary": diagnostics.summarize_input(smp, idx),
                            "candidate_boundary": {"frames": m, "motion": r["motion"][0], "psnr": px.get("psnr"), "ssim": px.get("ssim")},
                            "native_boundary": {"frames": t, "motion": r["motion"][1]},
                        },
                        fallback={"index": index, "sample_id": sample["sample_id"], "explanation": reason},
                    )
                elif len(err_controls) < diagnostics.MAX_PASSING_CONTROLS:
                    err_controls.append({
                        "index": index,
                        "sample_id": sample["sample_id"],
                        "candidate_boundary": {"frames": mine, "motion": row["motion"][0], "psnr": pixels.get("psnr"), "ssim": pixels.get("ssim")},
                        "native_boundary": {"frames": theirs, "motion": row["motion"][1]},
                    })
            diagnostics.record_suite(diagnostics.build_suite_record(
                suite=err_entry["suite"],
                source="task",
                benchmark=err_entry["benchmark"],
                metric="world_model_parity",
                status="error",
                expected_samples=count,
                samples=count - len(empty),
                failures=err_acc.rows,
                total_failures=err_acc.total,
                failure_kind_counts=err_acc.kind_counts,
                passing_controls=err_controls,
            ))

        diagnostics.safe_record("world_model_parity_error", _record_world_model_error)
        return err_entry
    collect_diag = diagnostics.current() is not None
    failures, passing_controls = [], []
    diag_acc = diagnostics.FailureAccumulator()
    for index, (sample, row) in enumerate(zip(suite.samples, rows)):
        mine, theirs = row["frames"]
        pixels = row["pixels"] or {}
        if mine != theirs:
            reason, kind = f"{mine} frames, native {theirs}", "invalid_numeric" if mine == 0 else "tolerance_exceeded"
        elif row["motion"][1] > 0 and row["motion"][0] < MIN_MOTION_RATIO * row["motion"][1]:
            reason, kind = f"frozen: motion {row['motion'][0]:.2f} vs native {row['motion'][1]:.2f}", "invalid_numeric"
        elif pixels.get("psnr", 0) < floor_psnr or pixels.get("ssim", 0) < floor_ssim:
            reason, kind = f"PSNR {pixels.get('psnr', 0):.1f} dB / SSIM {pixels.get('ssim', 0):.3f} below the floor", "tolerance_exceeded"
        else:
            reason, kind = None, "tolerance_exceeded"
        if reason:
            failures.append({"sample_id": sample["sample_id"], "explanation": reason})
            if collect_diag:
                diag_acc.add(
                    kind,
                    lambda idx=index, smp=sample, rsn=reason, m=mine, t=theirs, r=row, px=pixels: {
                        "index": idx,
                        "sample_id": smp["sample_id"],
                        "explanation": rsn,
                        "input_boundary": diagnostics.summarize_input(smp, idx),
                        "candidate_boundary": {"frames": m, "motion": r["motion"][0], "psnr": px.get("psnr"), "ssim": px.get("ssim")},
                        "native_boundary": {"frames": t, "motion": r["motion"][1]},
                    },
                    fallback={"index": index, "sample_id": sample["sample_id"], "explanation": reason},
                )
        elif collect_diag and len(passing_controls) < diagnostics.MAX_PASSING_CONTROLS:
            passing_controls.append({
                "index": index,
                "sample_id": sample["sample_id"],
                "candidate_boundary": {"frames": mine, "motion": row["motion"][0], "psnr": pixels.get("psnr"), "ssim": pixels.get("ssim")},
                "native_boundary": {"frames": theirs, "motion": row["motion"][1]},
            })
    entry = {"suite": "world-model-parity", "source": "task", "benchmark": "video parity (frames, motion, PSNR/SSIM)",
             "samples": count, "expected_samples": count, "passed": count - len(failures), "required_passes": count,
             "status": "pass" if not failures else "fail", "failures": failures[:5],
             "reasons": [f"{len(failures)} of {count} videos outside the floors"] if failures else [],
             "gate": {"min_psnr_db": floor_psnr, "min_ssim": floor_ssim, "min_motion_ratio": MIN_MOTION_RATIO}}
    diagnostics.safe_record(
        "world_model_parity",
        lambda: diagnostics.record_suite(diagnostics.build_suite_record(
            suite=entry["suite"],
            source="task",
            benchmark=entry["benchmark"],
            metric="world_model_parity",
            status=entry["status"],
            expected_samples=count,
            samples=count,
            failures=diag_acc.rows,
            total_failures=diag_acc.total,
            failure_kind_counts=diag_acc.kind_counts,
            passing_controls=passing_controls,
        )),
    )
    return entry
