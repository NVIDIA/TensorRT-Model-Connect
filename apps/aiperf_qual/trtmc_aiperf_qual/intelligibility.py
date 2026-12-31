# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Task-level check for generated speech: ASR round trip (``tts_intelligibility``).

Text-to-speech models that sample (Bark, MagpieTTS) produce a different waveform on every stream
of random numbers, so per-sample parity with the native model cannot judge them. Both sides speak
the same sentences; an ASR model transcribes both, and TRTMC's corpus word error rate against the text
is judged against the native model's by the paired bootstrap (``noninferiority``, the check's gate).
Every TRTMC output must also be valid audio (``tts-validity``): finite and not silent unless the native model
is silent for the same request, and over the suite TRTMC's durations match the native model's (the median
per-sentence ratio within VALID_DURATION_RATIO: a sampling model's single utterance may run to its length limit
on either side). Voice identity and prosody are not covered.
"""

from __future__ import annotations

import json
import statistics
import subprocess
from pathlib import Path
from typing import Any, Mapping

from . import absolute, diagnostics
from .config import Environment
from .generation import generate, generate_native
from .services import _serve_env
from .suites import build_suite

TRANSCRIBE = r"""
import json, sys
import numpy as np, soundfile, torch
from transformers import pipeline
items = json.loads(sys.argv[2])
asr = pipeline("automatic-speech-recognition", model=sys.argv[1], revision=sys.argv[3] or None,
               device=0 if torch.cuda.is_available() else -1)
rows = []
for path, rate in items:
    if path.endswith(".npy"):
        audio = np.asarray(np.load(path), dtype=np.float32).reshape(-1)
    else:
        audio, rate = soundfile.read(path, dtype="float32", always_2d=False)
        audio = audio.mean(axis=1) if audio.ndim == 2 else audio
    finite = bool(np.isfinite(audio).all())
    rms = float(np.sqrt(np.mean(np.square(np.nan_to_num(audio))))) if audio.size else 0.0
    text = asr({"raw": np.nan_to_num(audio), "sampling_rate": int(rate)})["text"] if audio.size else ""
    rows.append({"text": text, "seconds": audio.size / max(int(rate), 1), "finite": finite,
                 "dbfs": 20.0 * np.log10(rms) if rms > 0 else -1000.0})
print(json.dumps(rows))
"""
SILENCE_DBFS = -50.0
VALID_DURATION_RATIO = (0.5, 2.0)


def _audio(workdir: Path, record: Mapping[str, Any]) -> tuple[str, int] | None:
    """The generated audio of one request: the WAV the server wrote, else the saved sample array."""
    wavs = sorted(workdir.glob("output*.wav"))
    if wavs:
        return str(wavs[0]), 0
    observation = record.get("observation") or {}
    artifact = observation.get("artifact")
    if isinstance(artifact, str) and artifact.endswith(".npy") and Path(artifact).is_file():
        return artifact, int(observation.get("sample_rate") or 24000)
    return None


def run(environment: Environment, model: dict[str, Any], check: Mapping[str, Any], python: str,
        out: Path) -> dict[str, Any]:

    from .models import model_suite

    suite = build_suite(model_suite(check["suite"], model), environment)
    reuse = bool(check.get("reuse_outputs"))
    native, *_ = generate_native(environment, model, suite, python, out, "tts", reuse=reuse)
    audio = {side: [_audio(workdir, record) for workdir, record in outputs] for side, outputs in (
        ("candidate", generate(environment, model, "trtmc", out / "tts-candidate", suite, reuse=reuse)), ("native", native))}
    heard = {}
    for side, items in audio.items():
        present = [item for item in items if item]
        completed = subprocess.run([str(environment["serve_python"]), "-c", TRANSCRIBE, str(check.get(
            "asr_model", "openai/whisper-tiny")), json.dumps(present), str(check.get("asr_revision") or "")],
            capture_output=True, text=True,
            env={key: value for key, value in _serve_env(environment).items() if key != "HF_HUB_OFFLINE"},
            timeout=3600)
        if completed.returncode:
            raise RuntimeError(f"ASR failed: {completed.stderr[-400:]}")
        rows = iter(json.loads(completed.stdout.strip().splitlines()[-1]))
        heard[side] = [next(rows) if item else None for item in items]
    problems = [{"task": "tts", "gold": str(sample["request"].get("prompt", "")), "sample_id": sample["sample_id"],
                 "request": sample["request"]}
                for sample in suite.samples]
    sides = {side: {"observations": {"greedy": {index: {"text": row["text"]} for index, row in enumerate(rows) if row}},
                    "exit": {"greedy": 0}, "timings": {"greedy": {}}} for side, rows in heard.items()}
    item = {"suite": "tts-intelligibility", "metric": "wer",
            "gate": dict(check.get("gate") or {"margin": 2.0, "relative_margin": 0.10})}
    entry = absolute.judge(item, problems, sides["candidate"], sides["native"])
    entry.update(source="task", benchmark=f"ASR round trip ({check.get('asr_model')}, {suite.name})")
    def _record_tts_intelligibility() -> None:
        ledger, tts_acc, tts_controls = diagnostics.build_utterance_ledger_with_failures(
            problems,
            sides["candidate"]["observations"]["greedy"],
            sides["native"]["observations"]["greedy"],
            metric="wer",
            candidate_audio=heard["candidate"],
            native_audio=heard["native"],
            audio_paths=audio,
            missing_explanation="no candidate audio/transcript",
            include_boundary_summaries=False,
        )
        diagnostics.record_suite(diagnostics.build_suite_record(
            suite="tts-intelligibility",
            source="task",
            benchmark=entry["benchmark"],
            metric="wer",
            status=str(entry.get("status") or "unknown"),
            expected_samples=len(problems),
            samples=int(entry.get("samples") or 0),
            failures=tts_acc.rows,
            total_failures=tts_acc.total,
            failure_kind_counts=tts_acc.kind_counts,
            passing_controls=tts_controls,
            utterance_ledger=ledger,
            extra={"asr_model": check.get("asr_model", "openai/whisper-tiny"), "asr_revision": check.get("asr_revision")},
        ))

    diagnostics.safe_record("tts_intelligibility", _record_tts_intelligibility)
    return [entry, validity(problems, heard["candidate"], heard["native"])]


def validity(problems: list[dict[str, Any]], candidate: list[Mapping[str, Any] | None],
             native: list[Mapping[str, Any] | None]) -> dict[str, Any]:
    """Every TRTMC output is finite and not silent; the median of TRTMC's per-sentence duration ratios to the
    native outputs lies within VALID_DURATION_RATIO (outliers are reported, not failed: sampling). A sentence
    silent on both sides is the model's own output for that request, not a conversion defect: it is reported,
    not failed. Without a sentence both sides voiced (silent sentences give no duration ratio), the check has no
    duration evidence: an error."""
    low, high = VALID_DURATION_RATIO
    collect_diag = diagnostics.current() is not None
    failures, ratios, shared_silence = [], [], []
    passing_controls = []
    duration_outliers: list[dict[str, Any]] = []
    duration_outlier_count = 0
    diag_acc = diagnostics.FailureAccumulator()
    for index, (problem, mine, theirs) in enumerate(zip(problems, candidate, native)):
        if not mine:
            reason, kind = "no audio", "missing_output"
        elif not mine["finite"]:
            reason, kind = "non-finite samples", "invalid_numeric"
        elif not mine.get("seconds"):
            reason, kind = "empty audio", "invalid_numeric"
        elif mine["dbfs"] < SILENCE_DBFS:
            reason, kind = f"silent ({mine['dbfs']:.1f} dBFS)", "invalid_numeric"
        else:
            reason, kind = None, "tolerance_exceeded"
        if reason and _silent(mine) and _silent(theirs):
            shared_silence.append(problem["sample_id"])
        elif reason:
            failure = {"sample_id": problem["sample_id"], "explanation": reason}
            if theirs:
                failure["native_audio"] = {key: theirs.get(key) for key in ("finite", "dbfs", "seconds")}
            failures.append(failure)
            if collect_diag:
                diag_acc.add(
                    kind,
                    lambda idx=index, prob=problem, rsn=reason, m=mine, t=theirs: {
                        "index": idx,
                        "sample_id": prob["sample_id"],
                        "explanation": rsn,
                        "input_boundary": diagnostics.summarize_input(prob, idx),
                        "candidate_boundary": (
                            {
                                **{key: m.get(key) for key in ("finite", "dbfs", "seconds")},
                                **({"text_preview": diagnostics._preview_text(m.get("text"), 300)} if m.get("text") is not None else {}),
                            }
                            if m
                            else {"present": False}
                        ),
                        "native_boundary": (
                            {
                                **{key: t.get(key) for key in ("finite", "dbfs", "seconds")},
                                **({"text_preview": diagnostics._preview_text(t.get("text"), 300)} if t.get("text") is not None else {}),
                            }
                            if t
                            else {"present": False}
                        ),
                    },
                    fallback={"index": index, "sample_id": problem["sample_id"], "explanation": reason},
                )
        elif theirs and theirs.get("seconds"):
            ratio = mine["seconds"] / theirs["seconds"]
            ratios.append(ratio)
            if collect_diag:
                if low <= ratio <= high:
                    if len(passing_controls) < diagnostics.MAX_PASSING_CONTROLS:
                        def _add_ctrl(
                            idx: int = index,
                            prob: Mapping[str, Any] = problem,
                            r: float = ratio,
                            m: Mapping[str, Any] = mine,
                            t: Mapping[str, Any] = theirs,
                        ) -> None:
                            passing_controls.append({
                                "index": idx,
                                "sample_id": prob["sample_id"],
                                "duration_ratio": round(r, 4),
                                "candidate_boundary": {key: m.get(key) for key in ("finite", "dbfs", "seconds")},
                                "native_boundary": {key: t.get(key) for key in ("finite", "dbfs", "seconds")},
                            })

                        diagnostics.safe_record("tts_validity_control", _add_ctrl)
                else:
                    duration_outlier_count += 1
                    if len(duration_outliers) < diagnostics.MAX_LEDGER_FAILURES:
                        exp_msg = (
                            f"duration ratio {ratio:.2f} outside {low}..{high} "
                            f"(candidate {mine['seconds']:.2f}s vs native {theirs['seconds']:.2f}s)"
                        )

                        def _add_outlier(
                            idx: int = index,
                            prob: Mapping[str, Any] = problem,
                            r: float = ratio,
                            exp: str = exp_msg,
                            m: Mapping[str, Any] = mine,
                            t: Mapping[str, Any] = theirs,
                        ) -> None:
                            try:
                                input_b = diagnostics.summarize_input(prob, idx)
                            except Exception as exc:  # noqa: BLE001 - isolate input summary errors
                                session = diagnostics.current()
                                if session is not None:
                                    session.record_error("tts_validity_outlier_input", exc)
                                input_b = {"index": idx, "sample_id": str(prob.get("sample_id") or idx)}
                            duration_outliers.append({
                                "index": idx,
                                "sample_id": prob["sample_id"],
                                "duration_ratio": round(r, 4),
                                "explanation": exp,
                                "input_boundary": input_b,
                                "candidate_boundary": {key: m.get(key) for key in ("finite", "dbfs", "seconds")},
                                "native_boundary": {key: t.get(key) for key in ("finite", "dbfs", "seconds")},
                            })

                        diagnostics.safe_record("tts_validity_outlier", _add_outlier)
    count = len(problems)
    median = statistics.median(ratios) if ratios else None
    outside = sum(1 for ratio in ratios if not low <= ratio <= high)
    reasons = [f"{len(failures)} of {count} outputs invalid"] if failures else []
    duration_gate_failed = median is not None and not low <= median <= high
    if duration_gate_failed:
        reasons.append(f"median duration ratio {median:.2f} outside {low}..{high}")
    if collect_diag and duration_gate_failed and duration_outlier_count > 0:
        for row in duration_outliers:
            diag_acc.add(
                "tolerance_exceeded",
                lambda r=row: dict(r),
                fallback={"index": row["index"], "sample_id": row["sample_id"], "explanation": row["explanation"]},
            )
        extra_outliers = duration_outlier_count - len(duration_outliers)
        if extra_outliers > 0:
            diag_acc.total += extra_outliers
            diag_acc.kind_counts["tolerance_exceeded"] += extra_outliers
    notes = [f"median duration ratio {median:.2f}; {outside} of {len(ratios)} sentences beyond {low}..{high} "
             "(sampling)"] if median is not None else []
    if shared_silence:
        notes.append(f"{len(shared_silence)} of {count} sentences silent on both sides (the model's own output): "
                     + ", ".join(shared_silence[:10]))
    error = None if reasons or ratios else "no sentence with both TRTMC and native audio to compare durations"
    entry = {"suite": "tts-validity", "source": "task", "benchmark": "audio validity (finite, not silent, duration)",
             "samples": count, "expected_samples": count, "passed": count - len(failures), "required_passes": count,
             "status": "fail" if reasons else "error" if error else "pass", **({"error": error} if error else {}),
             "failures": failures[:10], "reasons": reasons, "notes": notes,
             "metrics": {"median_duration_ratio": median} if median is not None else {},
             "gate": {"min_dbfs": SILENCE_DBFS, "median_duration_ratio": list(VALID_DURATION_RATIO)}}
    diagnostics.safe_record(
        "tts_validity",
        lambda: diagnostics.record_suite(diagnostics.build_suite_record(
            suite="tts-validity",
            source="task",
            benchmark=entry["benchmark"],
            metric="audio_validity",
            status=entry["status"],
            expected_samples=count,
            samples=count,
            failures=diag_acc.rows,
            total_failures=diag_acc.total,
            failure_kind_counts=diag_acc.kind_counts,
            tolerated_outliers=(duration_outliers if (not duration_gate_failed and duration_outliers) else None),
            passing_controls=passing_controls,
            extra={"shared_silence": shared_silence, "outside_duration_ratio_count": outside},
        )),
    )
    return entry


def _silent(audio: Mapping[str, Any] | None) -> bool:
    """Finite audio with samples, quieter than SILENCE_DBFS (empty audio is not silence)."""
    return bool(audio and audio.get("finite") and audio.get("seconds") and audio.get("dbfs") is not None
                and audio["dbfs"] < SILENCE_DBFS)
