# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One evidence stream for quality, computation, and optional service workloads.

The transport records each profiling response once. Scorers keep reading that
response or its artifacts; this module derives timing evidence from the same
records. It contains no model topology, task scorer, or acceptance threshold.
"""

from __future__ import annotations

import errno
import hashlib
import inspect
import json
import math
import os
import select
import signal
import stat
import statistics
import threading
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from .artifacts import recorded_path, resolve_path
from . import aiperf_metrics, cancel
from .judge import CPU_REFERENCE_TIMING, GPU_BUSY_PERCENT
from .noninferiority import t_quantile

SCHEMA = "trtmc.qualification/v2"
TIMING_CONTRACT = "task-call-wall/v1"
_SESSION: ContextVar["Session | None"] = ContextVar("qualification_session", default=None)
_SERVICE: ContextVar[dict[str, Any]] = ContextVar("qualification_service", default={})
_WORKLOAD: ContextVar[dict[str, Any]] = ContextVar("qualification_workload", default={})
_ATTEMPT_ID: ContextVar[str | None] = ContextVar("qualification_attempt_id", default=None)


@contextmanager
def service(identity: Mapping[str, Any]) -> Iterator[None]:
    token = _SERVICE.set(dict(identity))
    try:
        yield
    finally:
        try:
            _SERVICE.reset(token)
        except ValueError:
            # Exiting from a different Context (for example a replica entered in a worker thread)
            # must never mask an active failure or GpuStateError during teardown.
            pass


@contextmanager
def workload(name: str, role: str, *, units: Sequence[Any] | None = None) -> Iterator[None]:
    """Roles describe consumers of one workload, rather than separate executors."""
    if role not in ("quality", "performance", "both", "service"):
        raise ValueError(f"unknown workload role {role!r}")
    token = _WORKLOAD.set({"name": name, "role": role, "units": list(units) if units is not None else None})
    try:
        yield
    finally:
        _WORKLOAD.reset(token)


def response_body(record: Mapping[str, Any]) -> dict[str, Any]:
    """The final JSON response carrying server timing, including buffered SSE."""
    found: dict[str, Any] = {}
    for response in record.get("responses") or []:
        try:
            body = json.loads(response.get("text") or "")
        except (TypeError, ValueError):
            continue
        if isinstance(body, dict):
            found = body
            if body.get("trtmc_timing"):
                return body
    return found


def _valid_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def observation(body: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(body.get("trtmc_observation"), Mapping):
        obs = dict(body["trtmc_observation"])
        if body.get("_observation_truncated") is True and "text" not in obs and _valid_sha256_hex(body.get("_observation_text_sha256")):
            obs["text"] = NormalizedSampleId(_HASH_ID_PREFIX + body["_observation_text_sha256"])
        return obs
    if body.get("_observation_truncated") is True:
        if isinstance(body.get("_choices_text"), str) or _valid_sha256_hex(body.get("_choices_text_sha256")):
            result = dict(body.get("usage") or {})
            if result.get("completion_tokens") is not None:
                result["output_tokens"] = result["completion_tokens"]
            if isinstance(body.get("_choices_text"), str):
                result["text"] = body["_choices_text"]
            elif _valid_sha256_hex(body.get("_choices_text_sha256")):
                result["text"] = NormalizedSampleId(_HASH_ID_PREFIX + body["_choices_text_sha256"])
            return result
        return {}
    result = dict(body.get("usage") or {})
    if result.get("completion_tokens") is not None:
        result["output_tokens"] = result["completion_tokens"]
    choices = body.get("choices") or []
    if choices:
        text = choices[0].get("text")
        if text is None:
            text = (choices[0].get("message") or choices[0].get("delta") or {}).get("content")
        if isinstance(text, str):
            result["text"] = text
    return result


def prepare(arguments: Sequence[str]) -> tuple[list[str], dict[str, Any] | None]:
    """Warm and observe a natural workload before sending its profiling requests."""
    args = list(arguments)
    active, descriptor = _SESSION.get(), _WORKLOAD.get()
    if active is None or not descriptor:
        return args, None
    natural = descriptor["role"] in ("quality", "both")
    warmup = 0 if active.smoke else int(active.measurement.get("warmup", 0))
    if natural and warmup > 0 and "--warmup-request-count" not in args:
        args += ["--warmup-request-count", str(warmup)]
    identity = dict(_SERVICE.get())
    concurrency = int(args[args.index("--concurrency") + 1]) if "--concurrency" in args else 1
    identity["concurrency"] = concurrency
    busy = active.gpu_probe()
    if not active.smoke and (busy is None or busy >= GPU_BUSY_PERCENT):
        from .services import ServiceError

        raise ServiceError(f"GPU idleness was not established before {descriptor['name']} "
                           f"(utilization {busy}); no benchmark requests were sent")
    metadata = {**descriptor, "identity": identity, "gpu_busy_percent": busy,
                "expected_requests": int(args[args.index("--request-count") + 1]) if "--request-count" in args else None,
                "warmup": int(args[args.index("--warmup-request-count") + 1])
                if "--warmup-request-count" in args else 0}
    return args, metadata


def record(run: Any, metadata: Mapping[str, Any] | None, *, deadline: float | None = None,
           strict_deadline: bool = False) -> None:
    active = _SESSION.get()
    if active is not None and metadata is not None:
        if deadline is not None or strict_deadline:
            active.record(run, metadata, deadline=deadline, strict_deadline=strict_deadline)
        else:
            active.record(run, metadata)


def attempt(name: str, side: str) -> None:
    """A fresh generation replaces the side's previous measurement, even if startup fails."""
    if (active := _SESSION.get()) is not None:
        active.attempts.add((name, side))


def can_reuse(directory: Path) -> bool:
    """Rechecking a saved output also needs the execution that measured it."""
    active = _SESSION.get()
    return active is None or any(
        resolve_path(active.out, row["output_ref"]["aiperf_run"]) == directory.resolve()
        for batch in active.batches if not batch.get("superseded") for row in batch["records"])


def _quarantine_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.quarantined")


def _quarantine_batches(path: Path, batch_ids: Sequence[int]) -> None:
    """Persist fail-closed invalidation for ``batch_ids`` if appending to ``path`` failed.
    First writes an atomic sidecar quarantine record; if even sidecar writes fail (e.g. ENOSPC or
    global write fault), renames ``path`` out of the way so a reloaded session never trusts it."""
    qpath = _quarantine_path(path)
    existing: set[int] = set()
    try:
        if qpath.is_file():
            data = json.loads(qpath.read_text(encoding="utf-8"))
            if isinstance(data, Mapping) and isinstance(data.get("superseded_batch_ids"), list):
                existing.update(int(x) for x in data["superseded_batch_ids"])
    except (OSError, ValueError, TypeError):
        pass
    payload = (json.dumps({"superseded_batch_ids": sorted(existing | {int(x) for x in batch_ids})}) + "\n").encode("utf-8")
    tmp = path.with_name(f".{qpath.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    fd: int | None = None
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        written = 0
        view = memoryview(payload)
        while written < len(payload):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(errno.EIO, "short write on quarantine sidecar")
            written += n
        os.close(fd)
        fd = None
        os.replace(tmp, qpath)
        return
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
    try:
        if path.exists():
            os.rename(path, path.with_name(f"{path.name}.quarantined.{uuid.uuid4().hex[:8]}"))
    except OSError:
        pass


def reset_ledger(path: Path) -> None:
    """Initialize a fresh execution ledger, clearing any stale quarantine sidecar from earlier runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    _quarantine_path(path).unlink(missing_ok=True)


def write_batches_snapshot(
    path: Path,
    batches: Sequence[Mapping[str, Any]],
    *,
    ensure_ascii: bool = True,
) -> None:
    """Write a resolved batch snapshot (recheck / alignment / recovery) so reload preserves active vs superseded state."""
    lines: list[str] = []
    for batch in batches:
        # Attempt commit/supersede state is already materialized on each batch; strip transient attempt_id so
        # reloading the snapshot without append-only commit_attempt events never falsely supersedes active batches.
        row = {key: value for key, value in batch.items() if key != "attempt_id"}
        lines.append(json.dumps(row, default=str, ensure_ascii=ensure_ascii) + "\n")
    path.write_text("".join(lines), encoding="utf-8")


def read_batches(path: Path) -> list[dict[str, Any]]:
    batches: list[dict[str, Any]] = []
    superseded: set[int] = set()
    committed_attempts: set[str] = set()
    qpath = _quarantine_path(path)
    if qpath.is_file():
        try:
            qdata = json.loads(qpath.read_text(encoding="utf-8"))
            if isinstance(qdata, Mapping) and isinstance(qdata.get("superseded_batch_ids"), list):
                superseded.update(int(x) for x in qdata["superseded_batch_ids"])
        except (OSError, ValueError, TypeError) as err:
            raise LedgerIntegrityError(f"corrupt quarantine sidecar {qpath}: {err}") from err
    if not path.exists():
        if path.parent.is_dir() and any(path.parent.glob(f"{path.name}.quarantined.*")):
            return []
    for line in path.read_text().split("\n"):
        if not line.strip():
            continue
        batch = json.loads(line)
        event = batch.get("event")
        if event == "supersede_failed_attempt":
            superseded.update(batch["batch_ids"])
        elif event == "commit_attempt":
            if batch.get("attempt_id"):
                committed_attempts.add(str(batch["attempt_id"]))
        elif "records" in batch:
            batches.append(batch)
    for batch in batches:
        attempt_id = batch.get("attempt_id")
        if batch["batch_id"] in superseded or (attempt_id is not None and str(attempt_id) not in committed_attempts):
            batch["superseded"] = True
    return batches


class LedgerIntegrityError(BaseException):
    """Unrecoverable execution ledger corruption or supersede persistence failure."""


def checkpoint() -> int:
    active = _SESSION.get()
    return len(active.batches) if active is not None else 0


def begin_attempt() -> tuple[Any, str | None]:
    """Start a speculative attempt whose batches remain pending until ``commit_attempt`` succeeds."""
    if _SESSION.get() is None:
        return None, None
    attempt_id = uuid.uuid4().hex
    return _ATTEMPT_ID.set(attempt_id), attempt_id


def end_attempt(token: Any) -> None:
    if token is not None:
        try:
            _ATTEMPT_ID.reset(token)
        except ValueError:
            pass


def committed_batch_count() -> int | None:
    """Return the number of batches committed to the active session, or None when no session is active."""
    active = _SESSION.get()
    return len(active.batches) if active is not None else None


def commit_attempt(attempt_id: str | None) -> None:
    """Persist positive completion for an attempt so reloaded sessions accept its batches."""
    cancel.check()
    active = _SESSION.get()
    if active is None or not attempt_id:
        return
    with active._hold_lock(deadline=time.monotonic() + 5.0):
        cancel.check()
        pending = [b for b in active.batches if b.get("attempt_id") == attempt_id and not b.get("superseded")]
        if not pending:
            return
        payload = (json.dumps({"event": "commit_attempt", "attempt_id": attempt_id}) + "\n").encode("utf-8")
        ledger_path = active.out / active.records_name
        try:
            status, _ = _append_line_bounded(
                ledger_path,
                payload,
                deadline=time.monotonic() + 1.0,
                strict_deadline=False,
            )
            if status != "written":
                raise LedgerIntegrityError(
                    f"failed to persist commit_attempt for attempt_id={attempt_id} (status={status})"
                )
        except BaseException as err:
            for batch in pending:
                batch["superseded"] = True
            _quarantine_batches(ledger_path, [batch["batch_id"] for batch in pending])
            if isinstance(err, LedgerIntegrityError):
                raise
            raise LedgerIntegrityError(
                f"failed to persist commit_attempt for attempt_id={attempt_id}: {err}"
            ) from err


def supersede(start: int) -> None:
    """Keep failed-attempt evidence, but never mix it with a replacement attempt."""
    active = _SESSION.get()
    if active is not None:
        with active._hold_lock(deadline=time.monotonic() + 5.0):
            batches = active.batches[start:]
            if batches:
                batch_ids = [batch["batch_id"] for batch in batches]
                payload = (json.dumps({"event": "supersede_failed_attempt", "batch_ids": batch_ids}) + "\n").encode("utf-8")
                ledger_path = active.out / active.records_name
                try:
                    status, _ = _append_line_bounded(
                        ledger_path,
                        payload,
                        deadline=time.monotonic() + 1.0,
                        strict_deadline=False,
                    )
                    if status != "written":
                        raise LedgerIntegrityError(
                            f"failed to persist supersede_failed_attempt for batch_ids "
                            f"{batch_ids} (status={status})"
                        )
                except BaseException as err:
                    for batch in batches:
                        batch["superseded"] = True
                    _quarantine_batches(ledger_path, batch_ids)
                    if isinstance(err, LedgerIntegrityError):
                        raise
                    raise LedgerIntegrityError(
                        f"failed to persist supersede_failed_attempt for batch_ids {batch_ids}: {err}"
                    ) from err
                for batch in batches:
                    batch["superseded"] = True


_LONG_ID_HASH_THRESHOLD = 16384
_HASH_ID_PREFIX = "__sha256__:"
_LITERAL_ID_PREFIX = "__lit__:"


class NormalizedSampleId(str):
    """String subclass marking a sample/conversation ID that has already passed through
    ``normalize_sample_id`` (or streaming hash decoding), preventing double-escaping."""


def normalize_sample_id(value: Any) -> Any:
    """Keep ordinary IDs verbatim while using disjoint encodings for oversized (>16 KiB) hashed IDs
    and literal IDs starting with reserved prefixes so distinct inputs can never alias."""
    if isinstance(value, NormalizedSampleId):
        return value
    if isinstance(value, str):
        if len(value) > _LONG_ID_HASH_THRESHOLD:
            return NormalizedSampleId(_HASH_ID_PREFIX + hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest())
        if value.startswith((_HASH_ID_PREFIX, _LITERAL_ID_PREFIX)):
            return NormalizedSampleId(_LITERAL_ID_PREFIX + value)
        return NormalizedSampleId(value)
    return value


def _stream_canonical_json(hasher: Any, value: Any) -> None:
    """Feed canonical ``json.dumps(..., sort_keys=True, separators=(",", ":"))`` bytes directly into
    ``hasher`` without allocating multi-megabyte intermediate copies for large media strings."""
    if isinstance(value, str):
        if len(value) <= 65536:
            hasher.update(json.dumps(value).encode("ascii"))
            return
        hasher.update(b'"')
        for start in range(0, len(value), 65536):
            hasher.update(json.dumps(value[start:start + 65536])[1:-1].encode("ascii"))
        hasher.update(b'"')
    elif isinstance(value, dict):
        hasher.update(b"{")
        first = True
        for key in sorted(value.keys()):
            if not first:
                hasher.update(b",")
            first = False
            hasher.update(json.dumps(str(key)).encode("ascii"))
            hasher.update(b":")
            _stream_canonical_json(hasher, value[key])
        hasher.update(b"}")
    elif isinstance(value, (list, tuple)):
        hasher.update(b"[")
        for idx, item in enumerate(value):
            if idx:
                hasher.update(b",")
            _stream_canonical_json(hasher, item)
        hasher.update(b"]")
    else:
        hasher.update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _canonical_json_sha256(value: Any) -> str:
    hasher = hashlib.sha256()
    _stream_canonical_json(hasher, value)
    return hasher.hexdigest()


def _append_line_bounded(path: Path, line_bytes: bytes, *, deadline: float | None = None,
                         strict_deadline: bool = False,
                         on_committed: Callable[[], None] | None = None) -> tuple[str, bool]:
    """Append ``line_bytes`` to a regular file ``path`` honoring ``deadline`` and rolling back any
    uncommitted or partial bytes even if interrupted between ``os.write`` and bookkeeping.

    Rejects non-regular files (such as FIFOs with or without readers) with ``LedgerIntegrityError``.
    Returns ``(status, timed_out)`` where ``status`` is:
      - ``"written"``: the complete line was written and ``on_committed`` completed.
      - ``"rolled_back"``: a partial or interrupted write was truncated back to its starting offset.
      - ``"not_written"``: no bytes were written (e.g. deadline expired before opening or writing)."""
    if strict_deadline:
        cancel.check()
    fd: int | None = None
    while True:
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                if strict_deadline:
                    cancel.check()
                return "not_written", True
        else:
            rem = 0.05
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NONBLOCK, 0o666)
            break
        except OSError as err:
            if err.errno == errno.ENXIO:
                try:
                    st_check = os.stat(path)
                except OSError:
                    st_check = None
                if st_check is None or not stat.S_ISREG(st_check.st_mode):
                    raise LedgerIntegrityError(f"refusing to append execution ledger to non-regular file {path}") from err
            if err.errno in (errno.ENXIO, errno.EAGAIN, errno.EWOULDBLOCK):
                if strict_deadline:
                    cancel.check()
                time.sleep(min(0.01, max(0.001, rem)))
                continue
            raise
    committed = False
    start_size: int | None = None
    total = len(line_bytes)

    def _rollback_to_start() -> str:
        if start_size is None:
            return "not_written"
        deferred_interrupt: BaseException | None = None
        result = "not_written"
        while True:
            try:
                cur_size = os.fstat(fd).st_size
                if cur_size > start_size:
                    os.ftruncate(fd, start_size)
                    result = "rolled_back"
                else:
                    result = "not_written"
                break
            except KeyboardInterrupt as interrupt:
                deferred_interrupt = interrupt
                continue
            except OSError as err:
                raise LedgerIntegrityError(
                    f"failed to roll back partial ledger write at {path}: {err}"
                ) from err
        if deferred_interrupt is not None:
            raise deferred_interrupt
        return result

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise LedgerIntegrityError(f"refusing to append execution ledger to non-regular file {path}")
        start_size = st.st_size
        written = 0
        view = memoryview(line_bytes)
        while written < total:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    rolled = _rollback_to_start()
                    committed = True  # already rolled back cleanly
                    if strict_deadline:
                        cancel.check()
                    return rolled, True
            else:
                rem = 0.05
            try:
                n = os.write(fd, view[written:])
                if n <= 0:
                    _rollback_to_start()
                    committed = True
                    raise TimeoutError("ledger write made no progress")
                written += n
            except BlockingIOError:
                if hasattr(select, "poll"):
                    poller = select.poll()
                    poller.register(fd, select.POLLOUT | select.POLLERR | select.POLLHUP)
                    ready = poller.poll(max(1, int(min(0.05, rem) * 1000)))
                    if deadline is not None and not ready and time.monotonic() >= deadline:
                        rolled = _rollback_to_start()
                        committed = True
                        if strict_deadline:
                            cancel.check()
                        return rolled, True
                else:
                    time.sleep(min(0.01, max(0.001, rem)))
        if on_committed is not None:
            on_committed()
        committed = True
        timed_out = bool(strict_deadline and deadline is not None and time.monotonic() >= deadline)
        return "written", timed_out
    finally:
        try:
            if not committed and fd is not None and start_size is not None:
                try:
                    st_fin = os.fstat(fd)
                    if stat.S_ISREG(st_fin.st_mode) and st_fin.st_size > start_size:
                        _rollback_to_start()
                except OSError as err:
                    raise LedgerIntegrityError(
                        f"failed to roll back interrupted ledger write at {path}: {err}"
                    ) from err
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass


@dataclass
class Session:
    out: Path
    measurement: Mapping[str, Any]
    gpu_probe: Callable[[], float | None]
    work_evidence: Callable[[Mapping[str, Any]], Any]
    same_work: Callable[[Any, Any], bool]
    smoke: bool = False
    request_problems: Callable[[Mapping[str, Any]], Sequence[str]] = lambda payload: ()
    batches: list[dict[str, Any]] = field(default_factory=list)
    records_name: str = "execution.jsonl"
    attempts: set[tuple[str, str]] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)
    _next_batch_id: int = field(default=0, init=False, repr=False, compare=False)

    @contextmanager
    def _hold_lock(self, *, deadline: float | None = None, strict_deadline: bool = False) -> Iterator[None]:
        """Acquire ``self._lock`` with SIGINT deferred across acquire, the bounded critical section,
        and release so a real SIGINT immediately after acquire() or before release() can never leave
        the ledger lock held and deadlock subsequent supersede()/commit_attempt() calls."""
        in_main_thread = threading.current_thread() is threading.main_thread()
        acquired = False
        released = False
        prev_sigint: Any = None
        sigint_state = {"deferred": False}
        body_failed = False

        def _defer_sigint(_signum: int, _frame: Any) -> None:
            sigint_state["deferred"] = True

        def _restore_sigint() -> None:
            nonlocal prev_sigint
            if in_main_thread and prev_sigint is not None:
                restore = prev_sigint
                prev_sigint = None
                try:
                    signal.signal(signal.SIGINT, restore)
                except (ValueError, OSError):
                    pass

        try:
            try:
                while not acquired:
                    if strict_deadline:
                        cancel.check()
                    if deadline is None:
                        wait_s = 0.05
                    else:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            if strict_deadline:
                                cancel.check()
                            raise TimeoutError("ledger lock wait exceeded run deadline")
                        wait_s = min(0.02, rem)
                    if in_main_thread and prev_sigint is None:
                        try:
                            prev_sigint = signal.signal(signal.SIGINT, _defer_sigint)
                        except (ValueError, OSError):
                            prev_sigint = None
                    acquired = self._lock.acquire(timeout=wait_s)
                    if not acquired:
                        _restore_sigint()
                        if sigint_state["deferred"]:
                            raise KeyboardInterrupt()
                if sigint_state["deferred"]:
                    raise KeyboardInterrupt()
                try:
                    yield
                except BaseException as err:
                    if not isinstance(err, Exception):
                        body_failed = True
                    raise
            finally:
                if acquired and not released:
                    self._lock.release()
                    released = True
        finally:
            if acquired and not released:
                try:
                    self._lock.release()
                except RuntimeError:
                    pass
                released = True
            _restore_sigint()
            if sigint_state["deferred"] and not body_failed:
                raise KeyboardInterrupt()

    def record(self, run: Any, metadata: Mapping[str, Any], *, deadline: float | None = None,
               strict_deadline: bool = False) -> None:
        from .absolute import capacity_rejection, unanswered

        if strict_deadline:
            cancel.check()
        if strict_deadline and deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("ledger recording exceeded run deadline")
        identity = dict(metadata["identity"])
        units = metadata.get("units")
        rows = []
        # For best-effort partial abort capture (strict_deadline=False), reserve independent time windows
        # for input indexing, raw record parsing, metrics capture, and atomic append so a huge inputs.json
        # can never starve raw row recovery.
        index_deadline = deadline
        raw_deadline = deadline
        metrics_deadline = deadline
        persist_deadline = deadline
        raw_share = 0.0
        metrics_share = 0.0
        if not strict_deadline and deadline is not None:
            now_mono = time.monotonic()
            remaining = max(0.0, deadline - now_mono)
            index_share = min(0.05, remaining * 0.20)
            raw_share = max(0.02, remaining * 0.50)
            metrics_share = max(0.01, remaining * 0.15)
            index_deadline = min(deadline, now_mono + index_share)
            raw_deadline = min(deadline, now_mono + index_share + raw_share)
            metrics_deadline = min(deadline, now_mono + index_share + raw_share + metrics_share)
            persist_deadline = max(deadline, metrics_deadline + max(0.15, remaining * 0.15))
        if hasattr(run, "conversation_indices"):
            ci_params = inspect.signature(run.conversation_indices).parameters
            ci_kw: dict[str, Any] = {}
            if "deadline" in ci_params:
                ci_kw["deadline"] = index_deadline
            if "strict_deadline" in ci_params:
                ci_kw["strict_deadline"] = strict_deadline
            indices = run.conversation_indices(**ci_kw)
        else:
            indices = {}
        index_truncated = bool(not strict_deadline and index_deadline is not None and time.monotonic() >= index_deadline)
        if not strict_deadline and deadline is not None:
            raw_start = time.monotonic()
            min_raw_window = min(0.05, max(0.02, raw_share))
            raw_deadline = max(raw_deadline, raw_start + min_raw_window)
            metrics_deadline = max(metrics_deadline, raw_deadline + min(0.02, metrics_share))
        if hasattr(run, "ledger_records"):
            records = run.ledger_records(deadline=raw_deadline, strict_deadline=strict_deadline)
        else:
            records = run.raw_records()
        truncated = bool(
            not strict_deadline
            and (index_truncated or (raw_deadline is not None and time.monotonic() >= raw_deadline))
        )
        for ordinal, raw in enumerate(records):
            if strict_deadline and deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("ledger recording exceeded run deadline")
            overflowed = set(raw.get("_overflow_fields") or ())
            body = response_body(raw)
            payload = raw.get("payload") or {}
            precomputed_sha = raw.get("_request_sha")
            request_key = str(precomputed_sha) if isinstance(precomputed_sha, str) and precomputed_sha else _canonical_json_sha256(payload)
            record_metadata = raw.get("metadata") or {}
            raw_sample = record_metadata.get("conversation_id")
            sample = normalize_sample_id(raw_sample) if raw_sample not in (None, "") else record_metadata.get("session_num", ordinal)
            try:
                position = indices[sample] if sample in indices else int(sample)
            except (TypeError, ValueError):
                position = ordinal
            unit = units[position] if units is not None and 0 <= position < len(units) else sample
            timing = body.get("trtmc_timing") or {}
            ms = timing.get("model_call_ms")
            try:
                ms = float(ms) if ms is not None else None
            except (TypeError, ValueError):
                ms = None
            valid_time = ms is not None and math.isfinite(ms) and ms > 0
            valid = (not overflowed) and not unanswered(raw) and not (
                raw.get("metadata") or {}).get("was_cancelled")
            try:
                work = self.work_evidence(observation(body)) if valid else None
            except (KeyError, TypeError, ValueError):
                work = None
            req_probs = list(self.request_problems(payload))
            if "payload" in overflowed:
                req_probs.append("payload_overflow_unverified")
            out_ref: dict[str, Any] = {
                "aiperf_run": recorded_path(self.out, run.directory),
                "record_index": ordinal,
                "request_id": body.get("request_id") or body.get("id"),
            }
            if raw.get("_source_file") is not None and raw.get("_source_record_index") is not None:
                out_ref["source_file"] = str(raw["_source_file"])
                out_ref["source_record_index"] = int(raw["_source_record_index"])
            rows.append({"sample_id": sample, "unit_id": str(unit), "request_sha": request_key,
                         "model_call_ms": ms if valid_time else None, "valid": bool(valid and valid_time),
                         "output_valid": bool(valid), "work": work,
                         **({"reference_device": timing["reference_device"]} if timing.get("reference_device") else {}),
                         "capacity_rejection": capacity_rejection(raw) if identity.get("side") == "candidate" else None,
                         "request_problems": req_probs,
                         "output_ref": out_ref})
        if strict_deadline:
            cancel.check()
        if strict_deadline and deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("ledger recording exceeded run deadline")
        captured_metrics = aiperf_metrics.capture(run, deadline=metrics_deadline, strict_deadline=strict_deadline)
        if strict_deadline:
            cancel.check()
        if strict_deadline and deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("ledger recording exceeded run deadline")
        if not strict_deadline and persist_deadline is not None:
            persist_deadline = max(persist_deadline, time.monotonic() + 0.15)
        attempt_id = _ATTEMPT_ID.get()
        with self._hold_lock(deadline=persist_deadline, strict_deadline=strict_deadline):
            if strict_deadline:
                cancel.check()
            if strict_deadline and deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("ledger recording exceeded run deadline")
            if self.batches:
                max_existing = max(int(b.get("batch_id", -1)) for b in self.batches)
                if max_existing + 1 > self._next_batch_id:
                    self._next_batch_id = max_existing + 1
            batch_id = self._next_batch_id
            self._next_batch_id += 1
            batch = {"schema_version": SCHEMA, "timing_contract": TIMING_CONTRACT, "batch_id": batch_id,
                     "workload": metadata["name"], "role": metadata["role"],
                     "identity": identity, "gpu_busy_percent": metadata["gpu_busy_percent"],
                     "warmup": metadata["warmup"], "expected_requests": metadata.get("expected_requests"),
                     "aiperf_exit": run.exit_code, "aiperf_metrics": captured_metrics, "records": rows,
                     **({"truncated": True} if truncated else {}),
                     **({"attempt_id": attempt_id} if attempt_id is not None else {})}
            line_bytes = (json.dumps(batch, default=str) + "\n").encode("utf-8")
            if strict_deadline:
                cancel.check()
            if strict_deadline and deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("ledger recording exceeded run deadline")
            self.out.mkdir(parents=True, exist_ok=True)
            write_status, write_timed_out = _append_line_bounded(
                self.out / self.records_name, line_bytes,
                deadline=persist_deadline, strict_deadline=strict_deadline,
                on_committed=lambda: self.batches.append(batch),
            )
            if strict_deadline:
                cancel.check()
            if write_timed_out and strict_deadline:
                err = TimeoutError("ledger write exceeded run deadline")
                setattr(err, "committed", write_status == "written")
                raise err

    def natural_performance(self, accuracy: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]:
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for batch in self.batches:
            if batch["role"] in ("quality", "both") and not batch.get("superseded") and not batch.get("informational"):
                grouped[batch["workload"]][batch["identity"].get("side", "unknown")].append(batch)
        for name, _ in self.attempts:
            grouped[name]  # a failed fresh attempt must not leave the previous timing visible
        excluded = {item["suite"]: int(item["out_of_capacity"]) for item in accuracy
                    if item.get("out_of_capacity") and item.get("status") != "error"}
        return [paired_dataset(name, sides.get("candidate", []), sides.get("reference", []), self.same_work,
                               excluded.get(name, 0))
                for name, sides in grouped.items()]


@contextmanager
def session(value: Session) -> Iterator[Session]:
    token = _SESSION.set(value)
    try:
        yield value
    finally:
        _SESSION.reset(token)


def paired_dataset(name: str, candidate: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]],
                   same_work: Callable[[Any, Any], bool], capacity_exclusions: int = 0) -> dict[str, Any]:
    """Describe the complete natural workload; never promote a matched subset to a gate.

    The interval describes variation across paired evaluation units, not repeated
    timing stability. Repeated seeds of one unit are averaged before the interval.
    Formal fixed-workload gates retain their existing repeated-run statistic.
    """
    sides = (candidate, reference)
    all_rows = [[row for batch in batches for row in batch["records"]] for batches in sides]
    excluded = {str(row["sample_id"]) for row in all_rows[0]
                if row.get("capacity_rejection")} if capacity_exclusions else set()
    if len(excluded) != capacity_exclusions:
        raise ValueError(f"{name}: recorded capacity rejections do not match the accuracy exclusions")
    rows = [[row for row in values if str(row["sample_id"]) not in excluded]
            for values in all_rows]
    indexed = [{(str(row["sample_id"]), row["request_sha"]): row for row in values} for values in rows]
    reasons = []
    complete = all(rows) and all(len(index) == len(values) for index, values in zip(indexed, rows))
    complete = complete and indexed[0].keys() == indexed[1].keys() and all(
        row["valid"] for values in rows for row in values)
    complete = complete and all(batch.get("aiperf_exit", 0) == 0 for batches in sides for batch in batches)
    if not complete:
        reasons.append("natural workload has missing, failed, duplicate, or unpaired responses")
    exported = all(batch.get("expected_requests") is None or len(batch["records"]) == batch["expected_requests"]
                   for batches in sides for batch in batches)
    if any(batch.get("expected_requests") is not None and len(batch["records"]) != batch["expected_requests"]
           for batches in sides for batch in batches):
        reasons.append("natural workload did not export every configured request")
    if any(row.get("request_problems") for values in rows for row in values):
        reasons.append("natural workload leaves computation parameters to backend defaults")
    identities = [[batch["identity"] for batch in batches] for batches in sides]
    precisions = [{item.get("precision") for item in values} for values in identities]
    if any(None in values or len(values) != 1 for values in precisions) or precisions[0] != precisions[1]:
        reasons.append("effective native and candidate precisions differ or are not recorded")
    cpu_reference = any(row.get("reference_device") == "cpu" for row in rows[1] if row["valid"])
    if cpu_reference:
        reasons.append(CPU_REFERENCE_TIMING)
    allowed_scopes = {"task-call-wall", "public_task_call_wall"}
    if any(item.get("timing_scope") not in allowed_scopes for values in identities for item in values):
        reasons.append("server task-call timing boundary is not declared")
    if any(item.get("concurrency") != 1 or item.get("replicas", 1) != 1 or item.get("mps")
           for values in identities for item in values):
        reasons.append("natural workload was not executed by isolated single replicas")
    for batches in sides:
        if any(batch.get("gpu_busy_percent") is None or batch["gpu_busy_percent"] >= GPU_BUSY_PERCENT for batch in batches):
            reasons.append("GPU idleness was not established before the natural workload")
        if any(not batch.get("warmup") for batch in batches):
            reasons.append("natural workload has no excluded warmup")
    pairs = [(indexed[0][key], indexed[1][key]) for key in indexed[0].keys() & indexed[1].keys()
             if indexed[0][key]["valid"] and indexed[1][key]["valid"]]
    def known_work(row: Mapping[str, Any]) -> bool:
        if row["work"] is None:
            return False
        signature = dict(row["work"])
        return (signature["output_tokens"] is not None if "output_tokens" in signature else
                all(value is not None for value in signature.values()))

    matches = [same_work(mine["work"], theirs["work"]) for mine, theirs in pairs]
    matched = sum(matches)
    unknown = sum(not equal and any(not known_work(row) for row in pair) for pair, equal in zip(pairs, matches))
    if pairs and matched != len(pairs):
        reasons.append(f"actual work differs or is unknown on {len(pairs) - matched} paired responses")
    # The native mode that answered (torch.compile, or eager in its place; eager in records written before),
    # none when the native side recorded nothing.
    # Only a native batch with a valid timed request names a mode (an eager floor batch that answered nothing
    # does not).
    answered = [batch["identity"] for batch in reference
                if any(row.get("valid") and str(row["sample_id"]) not in excluded for row in batch["records"])]
    modes = sorted({str(item.get("mode") or "eager") for item in answered})
    fallbacks = sorted({str(item["compile_fallback"]) for item in answered if item.get("compile_fallback")})
    result: dict[str, Any] = {"request": name, "reference_mode": "+".join(modes), "kind": "natural_dataset", "gate": False,
                              "timing_contract": TIMING_CONTRACT, "pairs": len(pairs), "matched_pairs": matched,
                              "different_work_pairs": len(pairs) - matched - unknown, "unknown_work_pairs": unknown,
                              "complete": bool(complete and exported),
                              "comparable": bool(pairs and not reasons), "light": "informational",
                              "out_of_capacity": len(excluded),
                              "reasons": list(dict.fromkeys(reasons)), "notes": [
                                  "Shared quality outputs; not an additional performance gate.",
                                  "Interval across evaluation units, not repeated-run timing stability.",
                                  *(f"Native torch.compile failed; eager answered in its place: {reason[:300]}"
                                    for reason in fallbacks)],
                              "candidate": {}, "reference": {},
                              # Structured as well as noted, so a summary can name the replaced compile.
                              **({"compile_fallback": fallbacks[0][:300]} if fallbacks else {})}
    # Report each side's entire valid workload, including unpaired responses.
    # Pair filtering is only for comparability, never for the displayed timings.
    for side, values, original, precision in zip(("candidate", "reference"), rows, all_rows, precisions):
        times = [row["model_call_ms"] for row in values if row["valid"]]
        result[side] = {"p50_ms": statistics.median(times) if times else None,
                        "total_ms": sum(times), "requests": len(values), "valid_requests": len(times),
                        "attempted_requests": len(original),
                        "precision": next(iter(precision)) if len(precision) == 1 else None}
        for key, unit, scale in (("output_tokens", "output tokens", 1), ("audio_10ms", "audio seconds", 0.01)):
            work = [dict(row["work"] or ()).get(key) for row in values if row["valid"]]
            work = [value * scale for value in work if isinstance(value, (int, float)) and value >= 0]
            if work:
                result[side][key] = {"p50": statistics.median(work), "total": sum(work), "requests": len(work)}
                result["notes"].append(f"{'TRTMC' if side == 'candidate' else 'Native'} {unit}: "
                                       f"p50 {statistics.median(work):g}, total {sum(work):g}, "
                                       f"recorded on {len(work)}/{len(times)} timed requests.")
    timed = all(result[side]["p50_ms"] is not None for side in ("candidate", "reference"))
    result["measurement_status"] = "unavailable" if not timed else "measured" if result["complete"] else "partial"
    if not pairs or cpu_reference:
        return result
    mine = [row["model_call_ms"] for row, _ in pairs]
    theirs = [row["model_call_ms"] for _, row in pairs]
    result["natural_task_speedup"] = sum(theirs) / sum(mine)
    if result["comparable"]:
        # Multiple seeds belong to one evaluation unit; they are not independent samples.
        units: dict[str, list[float]] = defaultdict(list)
        for c, n in pairs:
            units[c["unit_id"]].append(math.log(n["model_call_ms"] / c["model_call_ms"]))
        values = [statistics.fmean(items) for items in units.values()]
        center = statistics.fmean(values)
        result.update(speedup=math.exp(center), total_time_speedup=sum(theirs) / sum(mine), units=len(values))
        if len(values) > 1:
            half = t_quantile(0.95, len(values) - 1) * statistics.stdev(values) / len(values) ** 0.5
            result["speedup_interval90"] = [math.exp(center - half), math.exp(center + half)]
    return result
