# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic numerical failure boundary diagnostics (``numerical_diagnostics.json``).

Captures bounded per-suite failure ledgers (beyond ``report.json``'s 5-example summary),
stable ``failure_kind`` classification, boundary inputs/outputs, first-step token/text
divergence, passing controls, resolved runtime identity (precision, TF32 flags, tokenizer
and processor settings), and per-utterance WER/CER ledgers for ASR and TTS checks.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import shutil
import statistics
import tempfile
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Mapping, Sequence

from . import gold_metrics

SCHEMA_VERSION = "trtmc.numerical_diagnostics/v1"
FILENAME = "numerical_diagnostics.json"
ORIGINAL_FILENAME = "numerical_diagnostics.original.json"

FAILURE_KINDS = (
    "missing_output",
    "capacity_rejected",
    "parse_error",
    "invalid_numeric",
    "tolerance_exceeded",
)

MAX_LEDGER_FAILURES = 200
MAX_PASSING_CONTROLS = 3
MAX_UTTERANCES = 300
MAX_TOP_REGRESSIONS = 20
MAX_TEXT_PREVIEW = 512
MAX_TOKEN_PREVIEW = 64
MAX_NUMERIC_PREVIEW = 32
MAX_EXPLANATION_CHARS = 600
MAX_STRING_CHARS = 1024
MAX_KEY_CHARS = 128
MAX_HASH_FILE_BYTES = 16 * 1024 * 1024
MAX_SERIALIZED_BYTES = 2 * 1024 * 1024
MAX_DIAGNOSTIC_ERRORS = 32

_REQUEST_CONTROL_KEYS = (
    "temperature",
    "top_k",
    "top_p",
    "max_new_tokens",
    "max_tokens",
    "seed",
    "use_chat_template",
    "enable_thinking",
    "lossless_images",
    "num_inference_steps",
    "guidance_scale",
    "source_language",
    "target_language",
    "voice",
    "sample_rate",
)
_MEDIA_PATH_KEYS = ("image_path", "audio_path", "video_path", "left_image_path", "right_image_path")
_NUMERIC_SEQUENCE_KEYS = ("values", "actions", "scores", "logits", "boxes", "labels")
_SCALAR_OBS_KEYS = (
    "value",
    "score",
    "output_tokens",
    "height",
    "width",
    "frames",
    "seconds",
    "dbfs",
    "finite",
    "sample_rate",
    "action_dim",
    "latent_replay",
    "label",
    "sha256",
    "artifact",
    "depth_artifact",
    "valid_mask_artifact",
    "disparity_artifact",
    "structure_artifact",
    "artifact_directory",
)

_SESSION: ContextVar["Session | None"] = ContextVar("qualification_diagnostics_session", default=None)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _sha256_file_bounded(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    meta: dict[str, Any] = {"name": _preview_text(path.name, 200), "suffix": path.suffix.lower()[:32]}
    try:
        st = path.stat()
    except OSError:
        meta["exists"] = False
        return meta
    meta["exists"] = True
    meta["bytes"] = st.st_size
    if st.st_size <= MAX_HASH_FILE_BYTES and path.is_file() and not path.is_symlink():
        digest = hashlib.sha256()
        try:
            with path.open("rb") as handle:
                while chunk := handle.read(65536):
                    digest.update(chunk)
            meta["sha256"] = digest.hexdigest()[:16]
        except OSError:
            pass
    return meta


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num


def _preview_text(value: Any, limit: int = MAX_TEXT_PREVIEW) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [+{len(text) - limit} chars]"


def _json_safe(value: Any, *, depth: int = 0) -> Any:
    if depth > 6:
        return _preview_text(value, 160)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return _preview_text(value, MAX_STRING_CHARS)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return _preview_text(str(value), MAX_STRING_CHARS)
    if isinstance(value, Mapping):
        return {
            _preview_text(str(k), MAX_KEY_CHARS): _json_safe(v, depth=depth + 1)
            for k, v in list(value.items())[:100]
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth=depth + 1) for item in value[:MAX_UTTERANCES]]
    return _preview_text(value, 160)


def _scaled_l2_components(values: Sequence[float]) -> tuple[float, float]:
    """Return ``(scale, scaled_norm)`` such that ``L2(values) == scale * scaled_norm`` without squaring overflow."""
    scale = max((abs(v) for v in values), default=0.0)
    if scale == 0.0 or not math.isfinite(scale):
        return scale, 0.0
    inv = 1.0 / scale
    return scale, math.sqrt(sum((v * inv) ** 2 for v in values))


def _scaled_cosine(cfloats: Sequence[float], nfloats: Sequence[float]) -> float | None:
    """Overflow/underflow-safe cosine similarity between two equal-length finite float vectors."""
    sc, nc = _scaled_l2_components(cfloats)
    sn, nn = _scaled_l2_components(nfloats)
    if sc == 0.0 or sn == 0.0 or nc == 0.0 or nn == 0.0:
        return None
    if not (math.isfinite(sc) and math.isfinite(sn) and math.isfinite(nc) and math.isfinite(nn)):
        return None
    inv_c, inv_n = 1.0 / sc, 1.0 / sn
    dot = sum((a * inv_c) * (b * inv_n) for a, b in zip(cfloats, nfloats))
    val = dot / (nc * nn)
    return val if math.isfinite(val) else None


def classify_text_divergence(candidate_text: str | None, native_text: str | None) -> dict[str, Any] | None:
    """First character divergence between candidate and native text outputs."""
    if candidate_text is None or native_text is None:
        return None
    cand, nat = str(candidate_text), str(native_text)
    if cand == nat:
        return {"identical": True, "common_prefix_chars": len(cand), "candidate_len": len(cand), "native_len": len(nat)}
    limit = min(len(cand), len(nat))
    offset = 0
    while offset < limit and cand[offset] == nat[offset]:
        offset += 1
    ctx_start = max(0, offset - 24)
    return {
        "identical": False,
        "char_offset": offset,
        "common_prefix_chars": offset,
        "candidate_len": len(cand),
        "native_len": len(nat),
        "candidate_excerpt": _preview_text(cand[ctx_start : offset + 96], 160),
        "native_excerpt": _preview_text(nat[ctx_start : offset + 96], 160),
    }


def classify_token_divergence(
    candidate_ids: Sequence[Any] | None, native_ids: Sequence[Any] | None
) -> dict[str, Any] | None:
    """First token-ID divergence between candidate and native generated token sequences."""
    if not isinstance(candidate_ids, (list, tuple)) or not isinstance(native_ids, (list, tuple)):
        return None
    try:
        cand = [int(tok) for tok in candidate_ids]
        nat = [int(tok) for tok in native_ids]
    except (TypeError, ValueError, OverflowError):
        return None
    if cand == nat:
        return {"identical": True, "common_prefix_tokens": len(cand), "candidate_len": len(cand), "native_len": len(nat)}
    limit = min(len(cand), len(nat))
    step = 0
    while step < limit and cand[step] == nat[step]:
        step += 1
    win_start = max(0, step - 4)
    win_end = step + 8
    return {
        "identical": False,
        "step": step,
        "common_prefix_tokens": step,
        "candidate_token_id": cand[step] if step < len(cand) else None,
        "native_token_id": nat[step] if step < len(nat) else None,
        "candidate_len": len(cand),
        "native_len": len(nat),
        "candidate_window": cand[win_start:win_end],
        "native_window": nat[win_start:win_end],
    }


def summarize_input(problem: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Bounded input boundary summary for one sample."""
    summary: dict[str, Any] = {
        "index": index,
        "sample_id": _preview_text(
            problem.get("sample_id") or (f"{problem['task']}/{index}" if problem.get("task") else index), 200
        ),
    }
    if problem.get("task"):
        summary["task"] = _preview_text(problem["task"], 160)
    if problem.get("request_sha"):
        summary["request_sha"] = _preview_text(problem["request_sha"], 128)
    if problem.get("gold") is not None:
        gold_str = str(problem["gold"])
        summary["gold_preview"] = _preview_text(gold_str, 240)
        summary["gold_sha256"] = _sha256_text(gold_str)
    request = problem.get("request")
    if isinstance(request, Mapping):
        if isinstance(request.get("prompt"), str):
            summary["prompt_preview"] = _preview_text(request["prompt"], 240)
            summary["prompt_sha256"] = _sha256_text(request["prompt"])
        elif isinstance(request.get("text"), str):
            summary["prompt_preview"] = _preview_text(request["text"], 240)
            summary["prompt_sha256"] = _sha256_text(request["text"])
        if isinstance(request.get("token_ids"), (list, tuple)):
            tids = list(request["token_ids"])
            summary["input_token_ids_len"] = len(tids)
            summary["input_token_ids_head"] = [_json_safe(x) for x in tids[:MAX_TOKEN_PREVIEW]]
        controls = {
            key: _json_safe(request[key])
            for key in _REQUEST_CONTROL_KEYS
            if key in request and request[key] is not None
        }
        if controls:
            summary["controls"] = controls
        media = {
            key: _sha256_file_bounded(str(request[key]))
            for key in _MEDIA_PATH_KEYS
            if isinstance(request.get(key), str) and request[key]
        }
        if media:
            summary["media"] = media
    return summary


def _summarize_numeric_sequence(seq: Sequence[Any]) -> dict[str, Any]:
    total = len(seq)
    floats: list[float] = []
    non_finite = 0
    unparseable = 0
    for item in seq:
        num = _safe_float(item)
        if num is None:
            unparseable += 1
        elif not math.isfinite(num):
            non_finite += 1
        else:
            floats.append(num)
    info: dict[str, Any] = {
        "len": total,
        "finite": non_finite == 0 and unparseable == 0,
    }
    if non_finite:
        info["non_finite_count"] = non_finite
    if unparseable:
        info["unparseable_count"] = unparseable
    if floats:
        info["min"] = min(floats)
        info["max"] = max(floats)
        try:
            mean_val = statistics.fmean(floats)
            info["mean"] = mean_val if math.isfinite(mean_val) else str(mean_val)
        except (OverflowError, ValueError):
            info["mean"] = "overflow"
    info["head"] = [_json_safe(x) for x in seq[:MAX_NUMERIC_PREVIEW]]
    return info


def summarize_observation(observation: Any, *, timing: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Bounded output boundary summary for one candidate or native observation/record."""
    if observation is None:
        return {"present": False}
    if not isinstance(observation, Mapping):
        text = str(observation)
        return {"present": True, "type": type(observation).__name__, "preview": _preview_text(text)}
    summary: dict[str, Any] = {"present": True}
    text_val = observation.get("text")
    if text_val is None and "model_output" in observation:
        text_val = observation.get("model_output")
    if isinstance(text_val, str):
        summary["text_preview"] = _preview_text(text_val)
        summary["text_len"] = len(text_val)
        summary["text_sha256"] = _sha256_text(text_val)
    elif text_val is not None:
        summary["text_type"] = type(text_val).__name__
        summary["text_preview"] = _preview_text(text_val, 240)
    if "actual" in observation:
        summary["actual"] = _preview_text(observation.get("actual"), 240)
    if "passed" in observation:
        summary["passed"] = bool(observation.get("passed"))
    if "unparsed" in observation:
        summary["unparsed"] = bool(observation.get("unparsed"))
    if "missing" in observation:
        summary["missing"] = bool(observation.get("missing"))
    if isinstance(observation.get("token_ids"), (list, tuple)):
        tids = list(observation["token_ids"])
        summary["token_ids_len"] = len(tids)
        summary["token_ids_head"] = [_json_safe(x) for x in tids[:MAX_TOKEN_PREVIEW]]
    for key in _NUMERIC_SEQUENCE_KEYS:
        val = observation.get(key)
        if isinstance(val, (list, tuple)):
            if val and isinstance(val[0], (list, tuple, Mapping)):
                summary[key] = {"len": len(val), "head": [_json_safe(x) for x in val[:8]]}
            else:
                summary[key] = _summarize_numeric_sequence(val)
    for key in _SCALAR_OBS_KEYS:
        if key in observation and observation[key] is not None:
            val = observation[key]
            if key.endswith("_artifact") and isinstance(val, str):
                summary[key] = _sha256_file_bounded(val)
            else:
                summary[key] = _json_safe(val)
    if isinstance(timing, Mapping):
        for tkey in ("prompt_tokens", "completion_tokens", "model_call_ms", "reference_device"):
            if timing.get(tkey) is not None:
                summary[tkey] = _json_safe(timing[tkey])
    return summary


def summarize_pair_diff(candidate_obs: Any, native_obs: Any) -> dict[str, Any] | None:
    """Bounded, overflow-safe differential summary between candidate and native observations."""
    if not isinstance(candidate_obs, Mapping) or not isinstance(native_obs, Mapping):
        return None
    diff: dict[str, Any] = {}
    tok_div = classify_token_divergence(candidate_obs.get("token_ids"), native_obs.get("token_ids"))
    if tok_div is not None:
        diff["token_divergence"] = tok_div
    cand_text = candidate_obs.get("text") if isinstance(candidate_obs.get("text"), str) else candidate_obs.get("model_output")
    nat_text = native_obs.get("text") if isinstance(native_obs.get("text"), str) else native_obs.get("model_output")
    if isinstance(cand_text, str) and isinstance(nat_text, str):
        text_div = classify_text_divergence(cand_text, nat_text)
        if text_div is not None:
            diff["text_divergence"] = text_div
    for key in ("values", "actions", "scores", "logits"):
        cseq, nseq = candidate_obs.get(key), native_obs.get(key)
        if not (isinstance(cseq, (list, tuple)) and isinstance(nseq, (list, tuple)) and cseq and nseq):
            continue
        if len(cseq) != len(nseq):
            diff[key] = {"length_mismatch": [len(cseq), len(nseq)]}
            continue
        cfloats = [_safe_float(x) for x in cseq]
        nfloats = [_safe_float(x) for x in nseq]
        if any(x is None or not math.isfinite(x) for x in cfloats) or any(x is None or not math.isfinite(x) for x in nfloats):
            diff[key] = {"non_finite": True, "len": len(cseq)}
            continue
        cf: list[float] = [float(x) for x in cfloats]  # type: ignore[arg-type]
        nf: list[float] = [float(x) for x in nfloats]  # type: ignore[arg-type]
        diffs = [abs(a - b) for a, b in zip(cf, nf)]
        finite_diffs = all(math.isfinite(d) for d in diffs)
        max_idx = max(range(len(diffs)), key=lambda i: (not math.isfinite(diffs[i]), diffs[i]))
        cosine = _scaled_cosine(cf, nf)
        if not finite_diffs:
            diff[key] = {
                "len": len(cseq),
                "diff_overflow": True,
                "max_diff_index": max_idx,
                "candidate_at_max": cf[max_idx],
                "native_at_max": nf[max_idx],
                "cosine": cosine,
            }
            continue
        sd, nd = _scaled_l2_components(diffs)
        sn, nn = _scaled_l2_components(nf)
        rel_l2: float | None = None
        if sn > 0.0 and nn > 0.0:
            if sd == 0.0:
                rel_l2 = 0.0
            else:
                try:
                    cand_rel = (sd / sn) * (nd / nn)
                    rel_l2 = cand_rel if math.isfinite(cand_rel) else None
                except (OverflowError, ZeroDivisionError):
                    rel_l2 = None
        try:
            mean_abs: Any = statistics.fmean(diffs)
            if not math.isfinite(mean_abs):
                mean_abs = str(mean_abs)
        except (OverflowError, ValueError):
            mean_abs = "overflow"
        diff[key] = {
            "len": len(cseq),
            "max_abs_diff": diffs[max_idx],
            "mean_abs_diff": mean_abs,
            "max_diff_index": max_idx,
            "candidate_at_max": cf[max_idx],
            "native_at_max": nf[max_idx],
            "relative_l2": rel_l2,
            "cosine": cosine,
        }
    for skey in ("value", "score"):
        if skey in candidate_obs or skey in native_obs:
            cnum = _safe_float(candidate_obs.get(skey))
            nnum = _safe_float(native_obs.get(skey))
            if cnum is not None and nnum is not None and math.isfinite(cnum) and math.isfinite(nnum):
                try:
                    delta = cnum - nnum
                    delta_val: Any = delta if math.isfinite(delta) else "overflow"
                except OverflowError:
                    delta_val = "overflow"
                diff[skey] = {"candidate": cnum, "native": nnum, "delta": delta_val}
            elif candidate_obs.get(skey) is not None or native_obs.get(skey) is not None:
                diff[skey] = {
                    "candidate": _json_safe(candidate_obs.get(skey)),
                    "native": _json_safe(native_obs.get(skey)),
                    "non_finite": True,
                }
    return diff or None


def classify_parity_self_check(
    observation: Any, compare: Callable[..., tuple[bool | None, str]], gate: Mapping[str, Any]
) -> tuple[str, str]:
    """Classify an unusable TRTMC parity observation into a stable ``failure_kind`` and explanation.

    Never collapses a present-but-malformed or non-finite output into ``NO_ANSWER``.
    """
    if observation is None:
        return "missing_output", "(no TRTMC answer)"
    if not isinstance(observation, Mapping):
        return "parse_error", f"unparseable TRTMC output (expected mapping, got {type(observation).__name__})"
    if not observation:
        return "missing_output", "empty TRTMC observation"
    try:
        self_ok, self_reason = compare(observation, observation, gate)
    except Exception as error:  # noqa: BLE001 - malformed observation fields
        return "parse_error", f"parse error in TRTMC output: {type(error).__name__}: {str(error)[:240]}"
    reason_text = str(self_reason or "unusable TRTMC output")[:300]
    low = reason_text.lower()
    if self_ok is False or any(tok in low for tok in ("non-finite", "nan", "inf", "finite", "silent", "frozen")):
        return "invalid_numeric", f"invalid TRTMC output: {reason_text}"
    if any(tok in low for tok in ("no ", "missing", "empty")):
        return "parse_error", f"incomplete/unparseable TRTMC output: {reason_text}"
    return "parse_error", f"unparseable TRTMC output: {reason_text}"


def classify_failure_kind_from_entry(failure: Mapping[str, Any]) -> str:
    """Infer a stable ``failure_kind`` from a generic report failure item when not explicitly tagged."""
    explicit = str(failure.get("failure_kind") or "").strip()
    if explicit in FAILURE_KINDS:
        return explicit
    actual = str(failure.get("actual") or "")
    explanation = str(failure.get("explanation") or "")
    low = f"{actual} {explanation}".lower()
    if (
        "(no trtmc answer)" in low
        or "no audio" in low
        or "no trtmc output" in low
        or "empty trtmc observation" in low
        or "missing candidate" in low
    ):
        return "missing_output"
    if "capacity" in low and ("exceed" in low or "reject" in low):
        return "capacity_rejected"
    if any(tok in low for tok in ("non-finite", "nan", "inf", "silent", "empty audio", "frozen")):
        return "invalid_numeric"
    if any(tok in low for tok in ("parse", "unparsed", "unreadable", "malformed")):
        return "parse_error"
    return "tolerance_exceeded"


class FailureAccumulator:
    """Memory-bounded failure ledger accumulator: keeps full counts while retaining at most ``cap`` detail rows."""

    def __init__(self, cap: int = MAX_LEDGER_FAILURES) -> None:
        self.cap = max(0, int(cap))
        self.total = 0
        self.kind_counts: Counter[str] = Counter()
        self.rows: list[dict[str, Any]] = []

    def add(
        self,
        failure_kind: str,
        make_row: Callable[[], Mapping[str, Any]],
        *,
        fallback: Mapping[str, Any] | None = None,
    ) -> None:
        kind = failure_kind if failure_kind in FAILURE_KINDS else "tolerance_exceeded"
        self.total += 1
        self.kind_counts[kind] += 1
        if len(self.rows) >= self.cap:
            return
        try:
            row = dict(make_row())
        except Exception as exc:  # noqa: BLE001 - diagnostic row creation must never abort judging
            record_error("failure_row", exc)
            row = dict(fallback or {})
            row.setdefault("explanation", f"diagnostic row collection error: {type(exc).__name__}")
        row["failure_kind"] = kind
        if "explanation" in row and isinstance(row["explanation"], str):
            row["explanation"] = row["explanation"][:MAX_EXPLANATION_CHARS]
        self.rows.append(_json_safe(row))

    def merge_from(self, other: "FailureAccumulator", *, extra_fields: Mapping[str, Any] | None = None) -> None:
        self.total += other.total
        self.kind_counts.update(other.kind_counts)
        for row in other.rows:
            if len(self.rows) >= self.cap:
                break
            merged = {**row, **(dict(extra_fields) if extra_fields else {})}
            self.rows.append(merged)


def build_utterance_ledger_with_failures(
    problems: Sequence[Mapping[str, Any]],
    candidate_observations: Mapping[int, Any],
    native_observations: Mapping[int, Any],
    *,
    metric: str = "wer",
    candidate_audio: Sequence[Mapping[str, Any] | None] | None = None,
    native_audio: Sequence[Mapping[str, Any] | None] | None = None,
    audio_paths: Mapping[str, Sequence[tuple[str, int] | None]] | None = None,
    missed_indices: set[int] | None = None,
    malformed_indices: Collection[int] | None = None,
    native_malformed_indices: Collection[int] | None = None,
    rejected_indices: Mapping[int, str] | None = None,
    candidate_timings: Mapping[int, Mapping[str, Any]] | None = None,
    native_timings: Mapping[int, Mapping[str, Any]] | None = None,
    missing_explanation: str = "(no TRTMC answer)",
    include_boundary_summaries: bool = True,
) -> tuple[dict[str, Any], FailureAccumulator, list[dict[str, Any]]]:
    """Stream per-utterance WER/CER ledger with bounded memory and full-corpus failure accounting.

    Counts and classifies failures across EVERY utterance (even past ``MAX_UTTERANCES``) while
    retaining at most ``MAX_UTTERANCES`` ledger rows, ``MAX_TOP_REGRESSIONS`` worst regressions,
    ``MAX_LEDGER_FAILURES`` detailed failure rows, and ``MAX_PASSING_CONTROLS`` controls.
    """
    unit_fn = gold_metrics._characters if metric == "cer" else gold_metrics._words
    utterances: list[dict[str, Any]] = []
    # Min-heap of size <= MAX_TOP_REGRESSIONS ordered so the smallest regression is popped first.
    top_heap: list[tuple[int, int, int, dict[str, Any]]] = []
    failures_acc = FailureAccumulator(MAX_LEDGER_FAILURES)
    passing_controls: list[dict[str, Any]] = []

    cand_total_err = 0
    nat_total_err = 0
    total_ref = 0
    total_utterances = len(problems)
    missed = missed_indices or set()
    malformed = set(malformed_indices or ())
    nat_malformed_set = set(native_malformed_indices or ())
    rejected = rejected_indices or {}

    for index, problem in enumerate(problems):
        gold = str(problem.get("gold") or "")
        ref_units = unit_fn(gold)
        ref_len = len(ref_units)
        cand_obs = candidate_observations.get(index)
        nat_obs = native_observations.get(index)
        cand_malformed = index in malformed and cand_obs is not None
        cand_present = cand_obs is not None and index not in missed and not cand_malformed
        nat_malformed = index in nat_malformed_set and nat_obs is not None
        nat_present = nat_obs is not None and not nat_malformed
        cand_text = gold_metrics._text(cand_obs) if cand_present else ""
        nat_text = gold_metrics._text(nat_obs) if nat_present else ""
        cand_err = gold_metrics._edit_distance(ref_units, unit_fn(cand_text))
        nat_err = gold_metrics._edit_distance(ref_units, unit_fn(nat_text))
        cand_total_err += cand_err
        nat_total_err += nat_err
        total_ref += ref_len
        delta_err = cand_err - nat_err
        sample_id = _preview_text(problem.get("sample_id") or index, 200)

        need_row = (
            len(utterances) < MAX_UTTERANCES
            or (
                cand_present
                and nat_present
                and delta_err > 0
                and (len(top_heap) < MAX_TOP_REGRESSIONS or (delta_err, cand_err, -index) > top_heap[0][:3])
            )
        )
        row: dict[str, Any] | None = None
        if need_row or (not cand_present or not nat_present or delta_err > 0) and len(failures_acc.rows) < failures_acc.cap:
            row = {
                "index": index,
                "sample_id": sample_id,
                "gold": _preview_text(gold, 300),
                "candidate_text": _preview_text(cand_text, 300),
                "native_text": _preview_text(nat_text, 300),
                "candidate_present": cand_present or cand_malformed,
                **({"candidate_malformed": True} if cand_malformed else {}),
                "native_present": nat_present or nat_malformed,
                **({"native_malformed": True} if nat_malformed else {}),
                "candidate_errors": cand_err,
                "native_errors": nat_err,
                "ref_units": ref_len,
                "delta_errors": delta_err,
                "candidate_rate": round(100.0 * cand_err / ref_len, 3) if ref_len else 0.0,
                "native_rate": round(100.0 * nat_err / ref_len, 3) if ref_len else 0.0,
            }
            req = problem.get("request") if isinstance(problem.get("request"), Mapping) else {}
            if req.get("seed") is not None:
                row["seed"] = _json_safe(req["seed"])
            if isinstance(req.get("audio_path"), str) and req["audio_path"]:
                row["input_audio"] = _preview_text(Path(req["audio_path"]).name, 200)
            if candidate_audio is not None and index < len(candidate_audio) and candidate_audio[index]:
                row["candidate_audio"] = {
                    k: _json_safe(candidate_audio[index].get(k))  # type: ignore[union-attr]
                    for k in ("finite", "dbfs", "seconds")
                    if k in candidate_audio[index]  # type: ignore[operator]
                }
            if native_audio is not None and index < len(native_audio) and native_audio[index]:
                row["native_audio"] = {
                    k: _json_safe(native_audio[index].get(k))  # type: ignore[union-attr]
                    for k in ("finite", "dbfs", "seconds")
                    if k in native_audio[index]  # type: ignore[operator]
                }
            if audio_paths:
                for side in ("candidate", "native"):
                    items = audio_paths.get(side)
                    if items and index < len(items) and items[index]:
                        path_str, rate = items[index]  # type: ignore[misc]
                        row[f"{side}_audio_ref"] = {"path": _preview_text(Path(path_str).name, 200), "sample_rate": rate}

        if row is not None and len(utterances) < MAX_UTTERANCES:
            utterances.append(row)
        if row is not None and cand_present and nat_present and delta_err > 0:
            heap_key = (delta_err, cand_err, -index, row)
            if len(top_heap) < MAX_TOP_REGRESSIONS:
                heapq.heappush(top_heap, heap_key)
            elif heap_key[:3] > top_heap[0][:3]:
                heapq.heapreplace(top_heap, heap_key)

        def _attach_boundaries(
            out: dict[str, Any],
            *,
            idx: int,
            prob: Mapping[str, Any],
            cobs: Any,
            nobs: Any,
            r: dict[str, Any] | None,
            with_timings: bool = False,
            with_diff: bool = False,
        ) -> dict[str, Any]:
            if include_boundary_summaries:
                out["input_boundary"] = summarize_input(prob, idx)
                out["candidate_boundary"] = summarize_observation(
                    cobs, timing=(candidate_timings or {}).get(idx) if with_timings else None
                )
                out["native_boundary"] = summarize_observation(
                    nobs, timing=(native_timings or {}).get(idx) if with_timings else None
                )
                if with_diff:
                    d = summarize_pair_diff(cobs, nobs)
                    if d:
                        out["diff"] = d
            elif r is not None:
                out["candidate_boundary"] = {
                    "text_preview": r["candidate_text"],
                    "errors": r["candidate_errors"],
                    "ref_units": r["ref_units"],
                    "rate": r["candidate_rate"],
                    **({"audio": r["candidate_audio"]} if "candidate_audio" in r else {}),
                    **({"audio_ref": r["candidate_audio_ref"]} if "candidate_audio_ref" in r else {}),
                }
                out["native_boundary"] = {
                    "text_preview": r["native_text"],
                    "errors": r["native_errors"],
                    "ref_units": r["ref_units"],
                    "rate": r["native_rate"],
                    **({"audio": r["native_audio"]} if "native_audio" in r else {}),
                    **({"audio_ref": r["native_audio_ref"]} if "native_audio_ref" in r else {}),
                }
            return out

        cand_missing_plain = False
        if cand_malformed:
            failures_acc.add(
                "parse_error",
                lambda idx=index, sid=sample_id, prob=problem, cobs=cand_obs, nobs=nat_obs, r=row: _attach_boundaries(
                    {
                        "index": idx,
                        "sample_id": sid,
                        "failure_kind": "parse_error",
                        "explanation": "malformed candidate output (failed metric answer schema)",
                    },
                    idx=idx, prob=prob, cobs=cobs, nobs=nobs, r=r,
                ),
                fallback={"index": index, "sample_id": sample_id},
            )
        elif index in rejected and not cand_present:
            failures_acc.add(
                "capacity_rejected",
                lambda idx=index, sid=sample_id, prob=problem, cobs=cand_obs, nobs=nat_obs, rsn=rejected[index], r=row: _attach_boundaries(
                    {
                        "index": idx,
                        "sample_id": sid,
                        "failure_kind": "capacity_rejected",
                        "explanation": f"capacity rejected: {rsn}",
                    },
                    idx=idx, prob=prob, cobs=cobs, nobs=nobs, r=r,
                ),
                fallback={"index": index, "sample_id": sample_id},
            )
        elif not cand_present:
            cand_missing_plain = True
            miss_exp = (
                f"{missing_explanation} (native also missing)"
                if (not nat_present and not nat_malformed)
                else missing_explanation
            )
            failures_acc.add(
                "missing_output",
                lambda idx=index, sid=sample_id, prob=problem, cobs=cand_obs, nobs=nat_obs, r=row, exp=miss_exp: _attach_boundaries(
                    {
                        "index": idx,
                        "sample_id": sid,
                        "failure_kind": "missing_output",
                        "explanation": exp,
                    },
                    idx=idx, prob=prob, cobs=cobs, nobs=nobs, r=r,
                ),
                fallback={"index": index, "sample_id": sample_id},
            )

        if nat_malformed:
            failures_acc.add(
                "parse_error",
                lambda idx=index, sid=sample_id, prob=problem, cobs=cand_obs, nobs=nat_obs, r=row: _attach_boundaries(
                    {
                        "index": idx,
                        "sample_id": sid,
                        "failure_kind": "parse_error",
                        "explanation": "malformed native output (failed metric answer schema)",
                    },
                    idx=idx, prob=prob, cobs=cobs, nobs=nobs, r=r,
                ),
                fallback={"index": index, "sample_id": sample_id},
            )
        elif not nat_present and not cand_missing_plain:
            failures_acc.add(
                "missing_output",
                lambda idx=index, sid=sample_id, prob=problem, cobs=cand_obs, nobs=nat_obs, r=row: _attach_boundaries(
                    {
                        "index": idx,
                        "sample_id": sid,
                        "failure_kind": "missing_output",
                        "explanation": "missing native usable output",
                    },
                    idx=idx, prob=prob, cobs=cobs, nobs=nobs, r=r,
                ),
                fallback={"index": index, "sample_id": sample_id},
            )

        if cand_present and nat_present:
            if delta_err > 0:
                failures_acc.add(
                    "tolerance_exceeded",
                    lambda idx=index, sid=sample_id, prob=problem, cobs=cand_obs, nobs=nat_obs, ce=cand_err, ne=nat_err, ru=ref_len, r=row: _attach_boundaries(
                        {
                            "index": idx,
                            "sample_id": sid,
                            "failure_kind": "tolerance_exceeded",
                            "explanation": f"{metric.upper()} regression: {ce} vs native {ne} / {ru}",
                        },
                        idx=idx, prob=prob, cobs=cobs, nobs=nobs, r=r, with_timings=True, with_diff=True,
                    ),
                    fallback={"index": index, "sample_id": sample_id},
                )
            elif len(passing_controls) < MAX_PASSING_CONTROLS and delta_err <= 0:
                passing_controls.append({
                    "index": index,
                    "sample_id": sample_id,
                    "input_boundary": summarize_input(problem, index),
                    "candidate_boundary": summarize_observation(cand_obs),
                    "native_boundary": summarize_observation(nat_obs),
                })

    top_regressing = [
        item[3]
        for item in sorted(top_heap, key=lambda t: (-t[0], -t[1], -t[2]))
    ]
    truncated = max(0, total_utterances - len(utterances))
    ledger = {
        "metric": metric,
        "total_utterances": total_utterances,
        "truncated_utterances": truncated,
        "candidate_total_errors": cand_total_err,
        "native_total_errors": nat_total_err,
        "total_ref_units": total_ref,
        "candidate_corpus_rate": round(100.0 * cand_total_err / total_ref, 4) if total_ref else 0.0,
        "native_corpus_rate": round(100.0 * nat_total_err / total_ref, 4) if total_ref else 0.0,
        "top_regressing_utterances": top_regressing,
        "utterances": utterances,
    }
    return ledger, failures_acc, passing_controls


def build_utterance_ledger(
    problems: Sequence[Mapping[str, Any]],
    candidate_observations: Mapping[int, Any],
    native_observations: Mapping[int, Any],
    *,
    metric: str = "wer",
    candidate_audio: Sequence[Mapping[str, Any] | None] | None = None,
    native_audio: Sequence[Mapping[str, Any] | None] | None = None,
    audio_paths: Mapping[str, Sequence[tuple[str, int] | None]] | None = None,
) -> dict[str, Any]:
    """Per-utterance WER/CER error ledger allowing exact CPU recomputation of corpus rate."""
    ledger, _, _ = build_utterance_ledger_with_failures(
        problems,
        candidate_observations,
        native_observations,
        metric=metric,
        candidate_audio=candidate_audio,
        native_audio=native_audio,
        audio_paths=audio_paths,
    )
    return ledger


def _retained_failure_event_count(
    failures: Sequence[Mapping[str, Any]],
    capacity_detail: Sequence[Mapping[str, Any]] | None,
) -> int:
    """Count distinct failure events retained across ``failures`` and ``capacity_rejections_detail``."""
    count = len(failures)
    if not capacity_detail:
        return count
    retained_cap_indices = {
        row["index"]
        for row in failures
        if isinstance(row, Mapping)
        and row.get("failure_kind") == "capacity_rejected"
        and isinstance(row.get("index"), int)
        and not isinstance(row.get("index"), bool)
    }
    for row in capacity_detail:
        if not isinstance(row, Mapping):
            continue
        idx = row.get("index")
        if not (isinstance(idx, int) and not isinstance(idx, bool) and idx in retained_cap_indices):
            count += 1
    return count


def build_suite_record(
    *,
    suite: str,
    source: str,
    benchmark: str | None,
    metric: str | None,
    status: str,
    expected_samples: int,
    samples: int,
    failures: Sequence[Mapping[str, Any]],
    passing_controls: Sequence[Mapping[str, Any]] = (),
    tolerated_outliers: Sequence[Mapping[str, Any]] | None = None,
    capacity_rejections: Mapping[int, str] | None = None,
    utterance_ledger: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    total_failures: int | None = None,
    failure_kind_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Assemble one bounded per-suite numerical diagnostic record."""
    kind_counts: Counter[str] = Counter()
    normalized_failures: list[dict[str, Any]] = []
    for item in failures:
        kind = classify_failure_kind_from_entry(item)
        if failure_kind_counts is None:
            kind_counts[kind] += 1
        if len(normalized_failures) < MAX_LEDGER_FAILURES:
            normalized = dict(item)
            normalized["failure_kind"] = kind
            if "explanation" in normalized and isinstance(normalized["explanation"], str):
                normalized["explanation"] = normalized["explanation"][:MAX_EXPLANATION_CHARS]
            normalized_failures.append(_json_safe(normalized))
    if failure_kind_counts is not None:
        for k, v in failure_kind_counts.items():
            if int(v) > 0:
                kind_counts[str(k)] += int(v)
    base_total = max(int(total_failures), len(failures)) if total_failures is not None else len(failures)
    rejected_detail: list[dict[str, Any]] = []
    if capacity_rejections:
        for idx, reason in sorted(capacity_rejections.items()):
            kind_counts["capacity_rejected"] += 1
            if len(rejected_detail) < MAX_LEDGER_FAILURES:
                rejected_detail.append({"index": int(idx), "failure_kind": "capacity_rejected", "reason": str(reason)[:300]})
    effective_total = max(base_total + len(capacity_rejections or ()), sum(kind_counts.values()))
    retained_events = _retained_failure_event_count(normalized_failures, rejected_detail)
    record: dict[str, Any] = {
        "suite": _preview_text(suite, 200),
        "source": _preview_text(source, 80),
        "benchmark": _preview_text(benchmark, 200) if benchmark is not None else None,
        "metric": _preview_text(metric, 120) if metric is not None else None,
        "status": _preview_text(status, 40),
        "expected_samples": int(expected_samples),
        "samples": int(samples),
        "total_failures": effective_total,
        "truncated_failures": max(0, effective_total - retained_events),
        "failure_kind_counts": {k: v for k, v in sorted(kind_counts.items()) if v > 0},
        "failures": normalized_failures,
        "passing_controls": [_json_safe(ctrl) for ctrl in list(passing_controls)[:MAX_PASSING_CONTROLS]],
    }
    if tolerated_outliers:
        record["tolerated_outliers"] = [_json_safe(item) for item in list(tolerated_outliers)[:MAX_LEDGER_FAILURES]]
    if rejected_detail:
        record["capacity_rejections_detail"] = rejected_detail
    if utterance_ledger is not None:
        record["utterance_ledger"] = _json_safe(utterance_ledger)
    if extra:
        for k, v in extra.items():
            if v is not None and k not in record:
                record[_preview_text(str(k), MAX_KEY_CHARS)] = _json_safe(v)
    return record


def _enforce_size_budget(payload: dict[str, Any], *, max_bytes: int = MAX_SERIALIZED_BYTES) -> tuple[dict[str, Any], str]:
    """Ensure serialized ``numerical_diagnostics.json`` NEVER exceeds ``max_bytes`` while keeping counts exact."""
    if max_bytes < 2:
        raise ValueError("max_bytes must be >= 2 for valid JSON output")
    text = json.dumps(payload, indent=2, default=str) + "\n"
    orig_bytes = len(text.encode("utf-8"))
    if orig_bytes <= max_bytes:
        return payload, text

    compacted = json.loads(text)
    suites = compacted.get("suites") if isinstance(compacted.get("suites"), list) else []

    def _serialize(doc: dict[str, Any], *, indent: int | None = 2, compact: bool = False) -> tuple[str, int]:
        if compact:
            out = json.dumps(doc, separators=(",", ":"), default=str)
        else:
            out = json.dumps(doc, indent=indent, default=str) + "\n"
        return out, len(out.encode("utf-8"))

    def _stamp(
        doc: dict[str, Any],
        stage: str,
        cur_bytes: int | None,
        *,
        suites_omitted: bool = False,
        omitted_suite_count: int = 0,
    ) -> None:
        sb: dict[str, Any] = {
            "max_bytes": max_bytes,
            "original_bytes": orig_bytes,
            "truncated": True,
            "compaction_stage": stage,
        }
        if cur_bytes is not None:
            sb["final_bytes"] = cur_bytes
        if suites_omitted:
            sb["suites_omitted"] = True
            sb["omitted_suite_count"] = omitted_suite_count
        doc["size_budget"] = sb

    def _finalize(
        doc: dict[str, Any],
        stage: str,
        *,
        indent: int | None = 2,
        compact: bool = False,
        suites_omitted: bool = False,
        omitted_suite_count: int = 0,
    ) -> tuple[dict[str, Any], str] | None:
        est = 0
        out = ""
        sz = 0
        for _ in range(4):
            _stamp(doc, stage, est, suites_omitted=suites_omitted, omitted_suite_count=omitted_suite_count)
            out, sz = _serialize(doc, indent=indent, compact=compact)
            if sz == est:
                break
            est = sz
        if sz <= max_bytes and doc["size_budget"].get("final_bytes") == sz:
            return doc, out
        if sz <= max_bytes:
            # One final alignment pass if digit width shifted on the 4th iteration.
            _stamp(doc, stage, sz, suites_omitted=suites_omitted, omitted_suite_count=omitted_suite_count)
            out2, sz2 = _serialize(doc, indent=indent, compact=compact)
            if sz2 <= max_bytes and sz2 == sz:
                return doc, out2
        # If adding digits for final_bytes crossed max_bytes, try omitting final_bytes.
        _stamp(doc, stage, None, suites_omitted=suites_omitted, omitted_suite_count=omitted_suite_count)
        out3, sz3 = _serialize(doc, indent=indent, compact=compact)
        if sz3 <= max_bytes:
            return doc, out3
        return None

    # Stage 1: shrink per-utterance ledgers (preserving total_utterances, corpus totals, and top regressions).
    for suite in suites:
        ul = suite.get("utterance_ledger")
        if isinstance(ul, dict) and isinstance(ul.get("utterances"), list) and ul["utterances"]:
            ul["utterances"] = ul["utterances"][:20]
            ul["truncated_utterances"] = max(0, int(ul.get("total_utterances") or 0) - len(ul["utterances"]))
    if (done := _finalize(compacted, "trim_utterances")) is not None:
        return done

    # Stage 2: shrink detail lists proportionally while preserving exact total_failures and failure_kind_counts.
    for cap in (50, 10, 3):
        for suite in suites:
            trimmed_failure_detail = False
            if isinstance(suite.get("failures"), list) and len(suite["failures"]) > cap:
                suite["failures"] = suite["failures"][:cap]
                trimmed_failure_detail = True
            if isinstance(suite.get("tolerated_outliers"), list) and len(suite["tolerated_outliers"]) > cap:
                suite["tolerated_outliers"] = suite["tolerated_outliers"][:cap]
            if isinstance(suite.get("capacity_rejections_detail"), list) and len(suite["capacity_rejections_detail"]) > cap:
                suite["capacity_rejections_detail"] = suite["capacity_rejections_detail"][:cap]
                trimmed_failure_detail = True
            if trimmed_failure_detail:
                f_rows = suite.get("failures") if isinstance(suite.get("failures"), list) else []
                c_rows = suite.get("capacity_rejections_detail") if isinstance(suite.get("capacity_rejections_detail"), list) else []
                suite["truncated_failures"] = max(
                    0, int(suite.get("total_failures") or 0) - _retained_failure_event_count(f_rows, c_rows)
                )
            if isinstance(suite.get("passing_controls"), list) and len(suite["passing_controls"]) > min(cap, 2):
                suite["passing_controls"] = suite["passing_controls"][: min(cap, 2)]
            ul = suite.get("utterance_ledger")
            if isinstance(ul, dict) and isinstance(ul.get("utterances"), list):
                ul["utterances"] = []
                ul["truncated_utterances"] = int(ul.get("total_utterances") or 0)
        if (done := _finalize(compacted, f"cap_details_{cap}")) is not None:
            return done

    # Stage 3: strip heavy boundary sub-objects from detail rows and use compact JSON.
    for suite in suites:
        for key in ("failures", "tolerated_outliers", "passing_controls"):
            items = suite.get(key)
            if isinstance(items, list):
                for row in items:
                    if isinstance(row, dict):
                        for bkey in ("input_boundary", "candidate_boundary", "native_boundary", "diff"):
                            row.pop(bkey, None)
        ul = suite.get("utterance_ledger")
        if isinstance(ul, dict) and isinstance(ul.get("top_regressing_utterances"), list):
            ul["top_regressing_utterances"] = ul["top_regressing_utterances"][:5]
    if (done := _finalize(compacted, "strip_boundaries", indent=None)) is not None:
        return done

    # Stage 4: keep only aggregate suite summaries, counts, and bounded runtime identity.
    for suite in suites:
        if isinstance(suite.get("failures"), list):
            suite["failures"] = []
            suite["truncated_failures"] = int(suite.get("total_failures") or 0)
        suite["passing_controls"] = []
        suite.pop("tolerated_outliers", None)
        suite.pop("capacity_rejections_detail", None)
        ul = suite.get("utterance_ledger")
        if isinstance(ul, dict):
            ul["utterances"] = []
            ul["top_regressing_utterances"] = []
            ul["truncated_utterances"] = int(ul.get("total_utterances") or 0)
    # Re-bound every string across top-level metadata & runtime_identity WITHOUT slicing the top-level suites list
    # at _json_safe's generic 300-item detail cap so all aggregate suite summaries remain intact.
    sanitized_suites = [_json_safe(s) for s in suites]
    compacted = {
        _preview_text(str(k), MAX_KEY_CHARS): (sanitized_suites if k == "suites" else _json_safe(v))
        for k, v in compacted.items()
    }
    if (done := _finalize(compacted, "summary_only", indent=None)) is not None:
        return done
    if (done := _finalize(compacted, "summary_only", compact=True)) is not None:
        return done

    # Stage 5: minimal summary without heavy runtime_identity/rejudged/per-suite details.
    compact_suites = [
        {
            "suite": _preview_text(s.get("suite"), 120),
            "status": _preview_text(s.get("status"), 32),
            "total_failures": int(s.get("total_failures") or 0),
            "failure_kind_counts": _json_safe(s.get("failure_kind_counts") or {}),
            **(
                {"details_unavailable_compacted_prior": True}
                if s.get("details_unavailable_compacted_prior")
                else {}
            ),
        }
        for s in (compacted.get("suites") or ())
        if isinstance(s, Mapping)
    ]
    minimal: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model": _preview_text(compacted.get("model"), 160),
        "verdict": _json_safe(compacted.get("verdict") or {}),
        "summary": _json_safe(compacted.get("summary") or {}),
        "suites": compact_suites,
    }
    if (done := _finalize(minimal, "minimal_summary", compact=True)) is not None:
        return done
    minimal.pop("suites", None)
    if (done := _finalize(
        minimal,
        "minimal_summary",
        compact=True,
        suites_omitted=True,
        omitted_suite_count=len(compact_suites),
    )) is not None:
        return done

    # Stage 6: hard-checked minimal envelope guaranteed <= max_bytes for any max_bytes >= 2.
    for candidate_doc in (
        {
            "schema_version": SCHEMA_VERSION,
            "truncated": True,
            "original_bytes": orig_bytes,
            "max_bytes": max_bytes,
            "summary": _json_safe(compacted.get("summary") or {}),
        },
        {"schema_version": SCHEMA_VERSION, "truncated": True, "original_bytes": orig_bytes, "max_bytes": max_bytes},
        {"truncated": True, "original_bytes": orig_bytes},
        {"truncated": True},
        {"t": 1},
        {},
    ):
        out, sz = _serialize(candidate_doc, compact=True)
        if sz <= max_bytes:
            return candidate_doc, out
    return {}, "{}"


def _recompute_summary(suites_out: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total_kind_counts: Counter[str] = Counter()
    total_failures = 0
    failing_suites = 0
    error_suites = 0
    for suite_item in suites_out:
        st = suite_item.get("status")
        if st == "fail":
            failing_suites += 1
        elif st == "error":
            error_suites += 1
        total_failures += int(suite_item.get("total_failures") or 0)
        for k, v in (suite_item.get("failure_kind_counts") or {}).items():
            total_kind_counts[str(k)] += int(v)
    return {
        "total_suites": len(suites_out),
        "failing_suites": failing_suites,
        "error_suites": error_suites,
        "total_failures": total_failures,
        "failure_kind_counts": dict(sorted(total_kind_counts.items())),
    }


def _merge_suite_with_entry(recorded: Mapping[str, Any], entry: Mapping[str, Any]) -> dict[str, Any]:
    new_status = entry.get("status", recorded.get("status"))
    new_samples = entry.get("samples", recorded.get("samples"))
    new_expected = entry.get("expected_samples", recorded.get("expected_samples"))
    stale_evidence = (
        (new_status == "error" and recorded.get("status") != "error")
        or (
            entry.get("samples") is not None
            and recorded.get("samples") is not None
            and entry.get("samples") != recorded.get("samples")
        )
        or (
            entry.get("expected_samples") is not None
            and recorded.get("expected_samples") is not None
            and entry.get("expected_samples") != recorded.get("expected_samples")
        )
    )
    merged: dict[str, Any] = {
        **recorded,
        "status": new_status,
        "samples": new_samples,
        "expected_samples": new_expected,
        "passed": entry.get("passed"),
        "required_passes": entry.get("required_passes"),
        "out_of_capacity": entry.get("out_of_capacity"),
        "capacity_rejections": entry.get("capacity_rejections"),
        "informational": entry.get("informational"),
        "gate": _json_safe(entry.get("gate")),
        "metrics": _json_safe(entry.get("metrics")),
        "counts": _json_safe(entry.get("counts")) if entry.get("counts") is not None else None,
        "reasons": _json_safe(entry.get("reasons") or []),
        "notes": _json_safe(entry.get("notes") or []),
        "native": _json_safe(entry.get("native")) if entry.get("native") is not None else None,
        "error": _json_safe(entry.get("error")) if entry.get("error") is not None else None,
    }
    if stale_evidence:
        merged["failures"] = []
        merged["total_failures"] = 0
        merged["truncated_failures"] = 0
        merged["failure_kind_counts"] = {}
        merged["passing_controls"] = []
        merged["stale_evidence_cleared"] = True
        for stale_key in ("tolerated_outliers", "utterance_ledger", "capacity_rejections_detail"):
            merged.pop(stale_key, None)
    return {k: v for k, v in merged.items() if v is not None}


class Session:
    """In-memory diagnostic collector bound to one qualification run via ``ContextVar``."""

    def __init__(self) -> None:
        self.services: dict[str, list[dict[str, Any]]] = {"candidate": [], "reference": []}
        self.suites: dict[str, dict[str, Any]] = {}
        self.diagnostic_errors: list[dict[str, str]] = []

    def record_error(self, label: str, exc: BaseException) -> None:
        if len(self.diagnostic_errors) < MAX_DIAGNOSTIC_ERRORS:
            self.diagnostic_errors.append({
                "label": _preview_text(label, 120),
                "error": _preview_text(f"{type(exc).__name__}: {exc}", 300),
            })

    def record_service(self, side: str, identity: Mapping[str, Any]) -> None:
        bucket = "candidate" if side == "candidate" else "reference"
        compact = _json_safe(dict(identity))
        existing = self.services[bucket]
        if existing and existing[-1] == compact:
            return
        if len(existing) < 16:
            existing.append(compact)

    def record_suite(self, suite_record: Mapping[str, Any]) -> None:
        name = str(suite_record.get("suite") or "")
        if not name:
            return
        self.suites[name] = dict(suite_record)

    def append_suite_failures(
        self,
        suite_name: str,
        new_failures: Sequence[Mapping[str, Any]],
        *,
        status: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        """Append failures onto an existing suite record without losing prior counts, truncation, or extra metadata."""
        existing = self.suites.get(suite_name)
        if existing is None:
            return
        updated = dict(existing)
        if status is not None:
            updated["status"] = _preview_text(status, 40)
        kind_counts: Counter[str] = Counter(
            {str(k): int(v) for k, v in (existing.get("failure_kind_counts") or {}).items() if int(v) > 0}
        )
        rows = list(existing.get("failures") or ())
        added_total = 0
        failed_indices: set[int] = set()
        failed_sids: set[str] = set()
        for item in new_failures:
            kind = classify_failure_kind_from_entry(item)
            kind_counts[kind] += 1
            added_total += 1
            idx_val = item.get("index")
            if isinstance(idx_val, int) and not isinstance(idx_val, bool):
                failed_indices.add(idx_val)
            sid_val = item.get("sample_id")
            if sid_val is not None:
                sid_str = str(sid_val)
                failed_sids.add(sid_str)
                if sid_str.isdigit():
                    failed_indices.add(int(sid_str))
            if len(rows) < MAX_LEDGER_FAILURES:
                normalized = dict(item)
                normalized["failure_kind"] = kind
                if "explanation" in normalized and isinstance(normalized["explanation"], str):
                    normalized["explanation"] = normalized["explanation"][:MAX_EXPLANATION_CHARS]
                rows.append(_json_safe(normalized))
        prev_total = int(existing.get("total_failures") or len(existing.get("failures") or ()))
        new_total = prev_total + added_total
        updated["failures"] = rows
        updated["total_failures"] = new_total
        cap_rows = existing.get("capacity_rejections_detail")
        updated["truncated_failures"] = max(
            0, new_total - _retained_failure_event_count(rows, cap_rows if isinstance(cap_rows, list) else None)
        )
        updated["failure_kind_counts"] = {k: v for k, v in sorted(kind_counts.items()) if v > 0}
        if isinstance(existing.get("passing_controls"), list) and (failed_indices or failed_sids):
            updated["passing_controls"] = [
                ctrl
                for ctrl in existing["passing_controls"]
                if not (
                    isinstance(ctrl, Mapping)
                    and (
                        (
                            isinstance(ctrl.get("index"), int)
                            and not isinstance(ctrl.get("index"), bool)
                            and ctrl["index"] in failed_indices
                        )
                        or (ctrl.get("sample_id") is not None and str(ctrl["sample_id"]) in failed_sids)
                    )
                )
            ]
        if extra:
            for k, v in extra.items():
                if v is not None:
                    updated[_preview_text(str(k), MAX_KEY_CHARS)] = _json_safe(v)
        self.suites[suite_name] = updated

    def build_payload(
        self, result: Mapping[str, Any], model: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        candidate_cfg = (model or {}).get("candidate") if isinstance(model, Mapping) else {}
        reference_summary = dict(result.get("reference") or {})
        suites_out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entry in result.get("accuracy") or ():
            if not isinstance(entry, Mapping):
                continue
            suite_name = str(entry.get("suite") or "")
            seen.add(suite_name)
            recorded = self.suites.get(suite_name)
            if recorded is not None:
                suites_out.append(_merge_suite_with_entry(recorded, entry))
            else:
                raw_failures = list(entry.get("failures") or ())
                fallback = build_suite_record(
                    suite=suite_name,
                    source=str(entry.get("source") or "unknown"),
                    benchmark=entry.get("benchmark"),
                    metric=entry.get("benchmark"),
                    status=str(entry.get("status") or "unknown"),
                    expected_samples=int(entry.get("expected_samples") or 0),
                    samples=int(entry.get("samples") or 0),
                    failures=raw_failures,
                    extra={
                        "passed": entry.get("passed"),
                        "required_passes": entry.get("required_passes"),
                        "informational": entry.get("informational"),
                        "gate": entry.get("gate"),
                        "metrics": entry.get("metrics"),
                        "counts": entry.get("counts"),
                        "reasons": entry.get("reasons") or [],
                        "notes": entry.get("notes") or [],
                        "native": entry.get("native"),
                        "error": entry.get("error"),
                    },
                )
                suites_out.append(fallback)
        for name, recorded in self.suites.items():
            if name not in seen:
                suites_out.append(dict(recorded))

        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model": _json_safe(result.get("model")),
            "family": _json_safe(result.get("family")),
            "operation": _json_safe(result.get("operation")),
            "task": _json_safe(result.get("task")),
            "accuracy_source": _json_safe(result.get("accuracy_source")),
            "verdict": _json_safe(result.get("verdict") or {}),
            "runtime_identity": {
                "platform": _json_safe(result.get("platform") or {}),
                "candidate": {
                    "precision": _json_safe((candidate_cfg or {}).get("precision")),
                    "checkpoint": _json_safe((candidate_cfg or {}).get("checkpoint")),
                    "revision": _json_safe((candidate_cfg or {}).get("revision")),
                    "max_sequence_length": _json_safe((candidate_cfg or {}).get("max_sequence_length")),
                    "bundle": _json_safe(result.get("bundle")),
                    "services": list(self.services["candidate"]),
                },
                "reference": {
                    **_json_safe(reference_summary),
                    "reference_python": _json_safe(result.get("reference_python")),
                    "services": list(self.services["reference"]),
                },
            },
            "summary": _recompute_summary(suites_out),
            "suites": suites_out,
        }
        if result.get("rejudged") is not None:
            payload["rejudged"] = _json_safe(result["rejudged"])
        if self.diagnostic_errors:
            payload["diagnostic_errors"] = list(self.diagnostic_errors)
        return payload


@contextmanager
def session(collector: Session | None = None) -> Iterator[Session]:
    """Bind a diagnostic collector for the current qualification run."""
    active = collector if collector is not None else Session()
    token = _SESSION.set(active)
    try:
        yield active
    finally:
        try:
            _SESSION.reset(token)
        except ValueError:
            pass


def current() -> Session | None:
    return _SESSION.get()


def record_error(label: str, exc: BaseException) -> None:
    active = _SESSION.get()
    if active is not None:
        active.record_error(label, exc)


def safe_record(label: str, fn: Callable[[], None]) -> None:
    """Invoke a diagnostic recording callback without ever allowing it to break qualification."""
    if _SESSION.get() is None:
        return
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - diagnostics must never override a numerical verdict
        record_error(label, exc)


def record_service(side: str, identity: Mapping[str, Any]) -> None:
    active = _SESSION.get()
    if active is not None:
        try:
            active.record_service(side, identity)
        except Exception as exc:  # noqa: BLE001 - diagnostics must never break serving
            active.record_error("record_service", exc)


def record_suite(suite_record: Mapping[str, Any]) -> None:
    active = _SESSION.get()
    if active is not None:
        active.record_suite(suite_record)


def append_suite_failures(
    suite_name: str,
    new_failures: Sequence[Mapping[str, Any]],
    *,
    status: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    active = _SESSION.get()
    if active is not None:
        active.append_suite_failures(suite_name, new_failures, status=status, extra=extra)


def _atomic_write_text(out: Path, target: Path, text: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=out)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def write_diagnostics(
    out: Path,
    result: Mapping[str, Any],
    *,
    model: Mapping[str, Any] | None = None,
    collector: Session | None = None,
    max_bytes: int = MAX_SERIALIZED_BYTES,
) -> Path:
    """Atomically write bounded ``numerical_diagnostics.json`` next to ``report.json``."""
    active = collector or _SESSION.get() or Session()
    payload = active.build_payload(result, model=model)
    _, text = _enforce_size_budget(payload, max_bytes=max_bytes)
    return _atomic_write_text(out, out / FILENAME, text)


def refresh_diagnostics(
    out: Path,
    result: Mapping[str, Any],
    *,
    model: Mapping[str, Any] | None = None,
    collector: Session | None = None,
    rerun_suites: Collection[str] | None = None,
    max_bytes: int = MAX_SERIALIZED_BYTES,
) -> Path | None:
    """Refresh ``numerical_diagnostics.json`` alongside ``rejudge`` / ``recheck`` without dropping untouched suites.

    Suites listed in ``rerun_suites`` that did not record fresh evidence into ``collector`` (for example,
    when a recheck raised an exception) drop their stale prior failure rows rather than presenting old
    evidence alongside the new result entry.
    """
    target = out / FILENAME
    has_existing = target.is_file() and not target.is_symlink()
    has_new = collector is not None and (bool(collector.suites) or bool(collector.services["candidate"]) or bool(collector.services["reference"]))
    rerun_set = {str(s) for s in (rerun_suites or ()) if s}
    if not has_existing and not has_new and not rerun_set:
        return None
    if has_existing and not (out / ORIGINAL_FILENAME).exists():
        try:
            shutil.copy2(target, out / ORIGINAL_FILENAME)
        except OSError:
            pass

    base_doc: dict[str, Any] = {}
    if has_existing:
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base_doc = loaded
        except (OSError, ValueError):
            base_doc = {}

    merged_session = Session()
    # Preserve prior service runtime identities and existing suite boundary evidence for untouched suites.
    prev_rt = base_doc.get("runtime_identity") if isinstance(base_doc.get("runtime_identity"), Mapping) else {}
    for side in ("candidate", "reference"):
        prev_side = prev_rt.get(side) if isinstance(prev_rt.get(side), Mapping) else {}
        for svc in prev_side.get("services") or ():
            if isinstance(svc, Mapping):
                merged_session.record_service(side, svc)
    prior_compacted_suite_names: set[str] = set()
    for prev_suite in base_doc.get("suites") or ():
        if isinstance(prev_suite, Mapping) and prev_suite.get("suite"):
            sname = str(prev_suite["suite"])
            if prev_suite.get("details_unavailable_compacted_prior"):
                prior_compacted_suite_names.add(sname)
            if sname in rerun_set:
                continue
            merged_session.record_suite(prev_suite)
    seen_diag_errors: set[tuple[str, str]] = set()
    for prev_err in base_doc.get("diagnostic_errors") or ():
        if isinstance(prev_err, Mapping) and len(merged_session.diagnostic_errors) < MAX_DIAGNOSTIC_ERRORS:
            key = (str(prev_err.get("label") or ""), str(prev_err.get("error") or ""))
            if key not in seen_diag_errors:
                seen_diag_errors.add(key)
                merged_session.diagnostic_errors.append(dict(prev_err))
    if collector is not None:
        for side in ("candidate", "reference"):
            for svc in collector.services.get(side) or ():
                merged_session.record_service(side, svc)
        for sname, srec in collector.suites.items():
            merged_session.record_suite(srec)
        for err in collector.diagnostic_errors:
            if isinstance(err, Mapping) and len(merged_session.diagnostic_errors) < MAX_DIAGNOSTIC_ERRORS:
                key = (str(err.get("label") or ""), str(err.get("error") or ""))
                if key not in seen_diag_errors:
                    seen_diag_errors.add(key)
                    merged_session.diagnostic_errors.append(dict(err))

    # Build fresh payload aligned with result["accuracy"], dropping retired suites no longer in result["accuracy"].
    current_suite_names = {
        str(entry.get("suite") or "")
        for entry in (result.get("accuracy") or ())
        if isinstance(entry, Mapping) and entry.get("suite")
    }
    for sname in list(merged_session.suites):
        if sname not in current_suite_names:
            merged_session.suites.pop(sname, None)

    payload = merged_session.build_payload(result, model=model)
    # If prior diagnostics were compacted without per-suite records (e.g. minimal_summary/Stage 6) — or were already
    # refreshed from such a compacted prior — do not turn known non-zero or unavailable aggregate failure counts into
    # false zeros on subsequent refreshes without fresh collector evidence.
    prior_suites = base_doc.get("suites") if isinstance(base_doc.get("suites"), list) else []
    prior_summary = base_doc.get("summary") if isinstance(base_doc.get("summary"), Mapping) else {}
    prior_sb = base_doc.get("size_budget") if isinstance(base_doc.get("size_budget"), Mapping) else {}
    prior_total = prior_summary.get("total_failures")
    prior_total_int = int(prior_total) if isinstance(prior_total, int) and not isinstance(prior_total, bool) else 0
    prior_unavailable = bool(prior_summary.get("failure_counts_unavailable"))
    prior_preserved = bool(prior_summary.get("preserved_from_compacted_prior"))
    prior_saved_total = prior_summary.get("prior_compacted_total_failures")
    prior_effective_total = (
        prior_total_int
        if prior_total_int > 0
        else (int(prior_saved_total) if isinstance(prior_saved_total, int) and not isinstance(prior_saved_total, bool) else 0)
    )
    prior_suites_omitted = (
        not prior_suites
        and (
            prior_effective_total > 0
            or prior_unavailable
            or prior_preserved
            or bool(prior_sb.get("suites_omitted"))
            or bool(base_doc.get("truncated"))
            or prior_sb.get("compaction_stage") in ("minimal_summary", "tiny_fallback")
        )
    )
    prior_all_suites_compacted = bool(prior_suites) and all(
        isinstance(s, Mapping) and bool(s.get("details_unavailable_compacted_prior"))
        for s in prior_suites
    )
    prior_had_any_compacted_flag = any(
        isinstance(s, Mapping) and bool(s.get("details_unavailable_compacted_prior"))
        for s in prior_suites
    )
    prior_had_compacted_counts = (
        prior_suites_omitted
        or prior_preserved
        or prior_unavailable
        or prior_had_any_compacted_flag
    )
    new_suite_names = set(collector.suites) if collector is not None else set()
    if prior_had_compacted_counts:
        # Mark every non-refreshed suite that lacks per-suite failure detail so subsequent refreshes retain provenance.
        for s in (payload.get("suites") or ()):
            if not isinstance(s, dict):
                continue
            sname = str(s.get("suite") or "")
            if sname in new_suite_names:
                s.pop("details_unavailable_compacted_prior", None)
                continue
            if (
                prior_suites_omitted
                or prior_all_suites_compacted
                or sname in prior_compacted_suite_names
                or (not prior_had_any_compacted_flag and (prior_unavailable or prior_preserved))
            ):
                s["details_unavailable_compacted_prior"] = True

        cur_summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        prior_failing = int(prior_summary.get("failing_suites") or 0)
        prior_error = int(prior_summary.get("error_suites") or 0)
        prior_total_suites = int(prior_summary.get("total_suites") or 0)
        prior_suite_outcomes = {
            (str(s.get("suite") or ""), str(s.get("status") or ""))
            for s in prior_suites
            if isinstance(s, Mapping) and s.get("suite")
        }
        cur_suite_outcomes = {
            (str(s.get("suite") or ""), str(s.get("status") or ""))
            for s in (payload.get("suites") or ())
            if isinstance(s, Mapping) and s.get("suite")
        }
        same_suite_outcomes = (
            not prior_unavailable
            and not rerun_set
            and not new_suite_names
            and int(cur_summary.get("total_suites") or 0) == prior_total_suites
            and int(cur_summary.get("failing_suites") or 0) == prior_failing
            and int(cur_summary.get("error_suites") or 0) == prior_error
            and (not prior_suite_outcomes or prior_suite_outcomes == cur_suite_outcomes)
        )
        uncovered_compacted = any(
            isinstance(s, Mapping) and bool(s.get("details_unavailable_compacted_prior"))
            for s in (payload.get("suites") or ())
        )
        if same_suite_outcomes and prior_effective_total > 0 and (prior_suites_omitted or prior_preserved):
            cur_summary["total_failures"] = prior_effective_total
            cur_summary["failure_kind_counts"] = _json_safe(prior_summary.get("failure_kind_counts") or {})
            cur_summary["preserved_from_compacted_prior"] = True
        elif uncovered_compacted:
            cur_summary["total_failures"] = None
            cur_summary["failure_kind_counts"] = {}
            cur_summary["failure_counts_unavailable"] = True
            if prior_effective_total > 0:
                cur_summary["prior_compacted_total_failures"] = prior_effective_total
    # Preserve prior runtime_identity fields only when the refreshed result/model omits that section.
    if isinstance(prev_rt, Mapping):
        cand_rt = payload["runtime_identity"].get("candidate")
        prev_cand = prev_rt.get("candidate")
        if isinstance(prev_cand, Mapping) and isinstance(cand_rt, dict):
            has_model_cand = isinstance(model, Mapping) and isinstance(model.get("candidate"), Mapping)
            for k, v in prev_cand.items():
                if k == "services" or v is None or cand_rt.get(k) is not None:
                    continue
                if k == "bundle" and result.get("bundle") is None:
                    cand_rt[k] = _json_safe(v)
                elif k != "bundle" and not has_model_cand:
                    cand_rt[k] = _json_safe(v)
        ref_rt = payload["runtime_identity"].get("reference")
        prev_ref = prev_rt.get("reference")
        if isinstance(prev_ref, Mapping) and isinstance(ref_rt, dict):
            has_result_ref = isinstance(result.get("reference"), Mapping) and bool(result.get("reference"))
            for k, v in prev_ref.items():
                if k == "services" or v is None or ref_rt.get(k) is not None:
                    continue
                if k == "reference_python" and result.get("reference_python") is None:
                    ref_rt[k] = _json_safe(v)
                elif k != "reference_python" and not has_result_ref:
                    ref_rt[k] = _json_safe(v)
    _, text = _enforce_size_budget(payload, max_bytes=max_bytes)
    return _atomic_write_text(out, target, text)
