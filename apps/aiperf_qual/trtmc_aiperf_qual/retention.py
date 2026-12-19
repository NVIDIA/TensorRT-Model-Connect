# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disk retention of bundles and checkpoints after a model is qualified.

``retention`` in the environment (both default to ``retain``):

- ``bundle``: ``retain`` | ``delete_on_pass`` | ``delete_unless_error`` | ``delete_built_unless_error``.
  A bundle is deleted after its model's run when the verdict allows; an ``error`` or ``smoke-fail``
  verdict (a failure to fix and rerun) always keeps it. ``delete_built_unless_error`` deletes only a bundle the run itself
  built (a bundle that existed before the run is kept).
- ``hf_cache``: ``retain`` | ``delete_unused``. ``run-all`` deletes a checkpoint repository from
  ``hf_hub_cache`` once no remaining profile of the batch uses it (profiles sharing one run together).

Deletion is confined to the configured roots: one model directory below ``bundle_root`` and one
``models--<org>--<name>`` repository below ``hf_hub_cache``. Reference environments and reports
are kept: re-judging needs only the reports.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Mapping

from .config import ConfigError, Environment

BUNDLE_POLICIES = ("retain", "delete_on_pass", "delete_unless_error", "delete_built_unless_error")
HF_CACHE_POLICIES = ("retain", "delete_unused")
TEMPORARY_POLICIES = ("retain", "delete_on_pass", "delete_unless_error")
_FAILED_LIMIT_KEYS = (
    "failed_bundle_budget_bytes",
    "failed_bundle_ttl_seconds",
    "failed_hf_budget_bytes",
    "failed_hf_ttl_seconds",
)
_DIAGNOSTIC_SUFFIXES = frozenset({".json", ".jsonl", ".log", ".txt", ".md", ".html", ".yaml", ".yml"})
_DIAGNOSTIC_MAX_BYTES = 1 << 20  # 1 MiB
_HEAVY_SUFFIXES = frozenset({
    ".bundle", ".engine", ".plan", ".trt", ".onnx", ".safetensors",
    ".bin", ".pt", ".pth", ".ckpt", ".tar", ".tgz", ".gz", ".zip", ".npz", ".npy",
})
_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?$")
FAILED_BUNDLES_LEDGER = ".trtmc-failed-bundles.json"
FAILED_CHECKPOINTS_LEDGER = ".trtmc-failed-checkpoints.json"


def _read_failure_ledger(root: Path, filename: str) -> dict[str, dict[str, Any]]:
    path = root / filename
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    entries = data.get("entries") if isinstance(data.get("entries"), dict) else data
    out: dict[str, dict[str, Any]] = {}
    for key, meta in entries.items():
        if isinstance(key, str) and key and isinstance(meta, dict):
            out[key] = dict(meta)
    return out


def _write_failure_ledger(root: Path, filename: str, entries: Mapping[str, Mapping[str, Any]]) -> bool:
    try:
        if not root.is_dir():
            return False
        path = root / filename
        if path.is_symlink():
            return False
        payload = json.dumps({"entries": dict(entries)}, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{filename}.", dir=root)
    except OSError:
        return False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_name, path)
        return True
    except OSError:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        return False


def _file_sha256(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _bundle_artifact_fingerprint(directory: Path) -> dict[str, Any]:
    """Snapshot the heavy files and build receipts inside ``directory`` so stale failure ledgers
    cannot evict a replacement bundle built later into the same directory."""
    heavy: dict[str, dict[str, int]] = {}
    receipts: dict[str, str] = {}
    for root_dir, _, files in os.walk(directory, followlinks=False):
        for fname in sorted(files):
            fp = Path(root_dir) / fname
            if fp.is_symlink():
                continue
            try:
                st = fp.lstat()
            except OSError:
                continue
            rel = str(fp.relative_to(directory))
            if fname.endswith(".benchmark.json"):
                sha = _file_sha256(fp)
                if sha is not None:
                    receipts[rel] = sha
            if _is_small_diagnostic(fp, st.st_size):
                continue
            if fp.suffix.lower() in _HEAVY_SUFFIXES or st.st_size > _DIAGNOSTIC_MAX_BYTES:
                heavy[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "ino": st.st_ino}
    return {"heavy": heavy, "receipts": receipts}


def bundle_artifact_fingerprint(directory: Path) -> dict[str, Any]:
    """Public snapshot of heavy files and build receipts inside ``directory``."""
    if not directory.is_dir() or directory.is_symlink():
        return {"heavy": {}, "receipts": {}}
    return _bundle_artifact_fingerprint(directory)


def bundle_heavy_files(directory: Path) -> dict[str, dict[str, int]]:
    """Snapshot relative paths and stat identities of heavy files currently inside ``directory``."""
    return dict(bundle_artifact_fingerprint(directory)["heavy"])


def has_heavy_bundle_files(directory: Path) -> bool:
    if not directory.is_dir() or directory.is_symlink():
        return False
    return bool(_bundle_artifact_fingerprint(directory)["heavy"])


def _fingerprint_matches(directory: Path, recorded: Any, *, owned_files: Sequence[str] | None = None) -> bool:
    if not isinstance(recorded, Mapping):
        return False
    rec_heavy = recorded.get("heavy")
    rec_receipts = recorded.get("receipts")
    if not isinstance(rec_heavy, Mapping) or not rec_heavy:
        return False
    if not isinstance(rec_receipts, Mapping):
        return False
    current = _bundle_artifact_fingerprint(directory)
    if current["receipts"] != dict(rec_receipts):
        return False
    cur_heavy = current["heavy"]
    if not cur_heavy:
        return False
    if owned_files:
        owned = [str(rel) for rel in owned_files if isinstance(rel, str) and rel]
        matched_any = False
        for rel in owned:
            cur_meta = cur_heavy.get(rel)
            if cur_meta is None:
                continue
            if rec_heavy.get(rel) != cur_meta:
                return False
            matched_any = True
        return matched_any
    # Every currently present heavy file must match the recorded failed artifact identity.
    for rel, meta in cur_heavy.items():
        if rec_heavy.get(rel) != meta:
            return False
    return True


def _record_ledger_entry(
    root: Path,
    filename: str,
    key: str,
    *,
    profile: str = "",
    now: float | None = None,
    extra: Mapping[str, Any] | None = None,
    preserve_existing: bool = False,
) -> None:
    entries = _read_failure_ledger(root, filename)
    existing = entries.get(key) or {}
    profiles = [p for p in (existing.get("profiles") or []) if isinstance(p, str) and p]
    if existing.get("profile") and existing["profile"] not in profiles:
        profiles.append(str(existing["profile"]))
    if profile and profile not in profiles:
        profiles.append(profile)
    ts = time.time() if now is None else float(now)
    existing_ts = existing.get("failed_at")
    if preserve_existing and isinstance(existing_ts, (int, float)):
        ts = min(float(existing_ts), ts)
    entry: dict[str, Any] = {
        "failed_at": ts,
        "profile": profile or (profiles[-1] if profiles else ""),
        "profiles": profiles,
    }
    if extra:
        entry.update(extra)
    entries[key] = entry
    _write_failure_ledger(root, filename, entries)


def _clear_ledger_entry(root: Path, filename: str, key: str, *, profile: str = "") -> None:
    entries = _read_failure_ledger(root, filename)
    existing = entries.get(key)
    if existing is None:
        return
    if profile:
        profiles = [p for p in (existing.get("profiles") or []) if isinstance(p, str) and p]
        if existing.get("profile") and existing["profile"] not in profiles:
            profiles.append(str(existing["profile"]))
        if profiles:
            remaining = [p for p in profiles if p != profile]
            if remaining:
                existing["profiles"] = remaining
                existing["profile"] = remaining[-1]
                entries[key] = existing
                _write_failure_ledger(root, filename, entries)
                return
    entries.pop(key, None)
    _write_failure_ledger(root, filename, entries)


def record_failed_bundle(
    bundle_root: Path,
    bundle_rel: str,
    *,
    profile: str = "",
    now: float | None = None,
    owned_files: Sequence[str] | None = None,
    artifact_fingerprint: Mapping[str, Any] | None = None,
    preserve_existing: bool = False,
) -> None:
    """Persist a failed bundle directory and its artifact fingerprint in ``bundle_root`` so budgets and TTL
    survive across campaigns without ever evicting a later replacement bundle or untouched pre-existing weights."""
    if not bundle_rel or bundle_rel in (".", "..") or not bundle_root.is_dir():
        return
    resolved = _resolve_bundle_dir(bundle_root.resolve(), bundle_rel)
    if resolved is None:
        return
    fingerprint = _bundle_artifact_fingerprint(resolved)
    if not fingerprint["heavy"]:
        return
    if artifact_fingerprint is not None and not _fingerprint_matches(resolved, artifact_fingerprint, owned_files=owned_files):
        return
    extra: dict[str, Any] = {"artifact_fingerprint": fingerprint}
    if owned_files is not None:
        filtered = sorted({str(rel) for rel in owned_files if isinstance(rel, str) and rel in fingerprint["heavy"]})
        if not filtered:
            return
        existing = _read_failure_ledger(bundle_root, FAILED_BUNDLES_LEDGER).get(bundle_rel) or {}
        if preserve_existing and isinstance(existing.get("owned_files"), list):
            filtered = sorted(set(filtered) | {str(r) for r in existing["owned_files"] if str(r) in fingerprint["heavy"]})
        extra["owned_files"] = filtered
    _record_ledger_entry(
        bundle_root,
        FAILED_BUNDLES_LEDGER,
        bundle_rel,
        profile=profile,
        now=now,
        extra=extra,
        preserve_existing=preserve_existing,
    )


def clear_failed_bundle(bundle_root: Path, bundle_rel: str, *, profile: str = "") -> None:
    """Remove a bundle directory (or one profile's failure) from the failed ledger after a passing run."""
    if not bundle_rel or not bundle_root.is_dir():
        return
    _clear_ledger_entry(bundle_root, FAILED_BUNDLES_LEDGER, bundle_rel, profile=profile)


def record_failed_checkpoint(
    hub_cache: Path,
    repo_id: str,
    *,
    profile: str = "",
    now: float | None = None,
    preserve_existing: bool = False,
) -> None:
    """Persist a failed HF checkpoint repo in ``hub_cache`` so budgets and TTL survive across campaigns."""
    if not _REPO_ID.match(repo_id) or ".." in repo_id or not hub_cache.is_dir():
        return
    _record_ledger_entry(
        hub_cache,
        FAILED_CHECKPOINTS_LEDGER,
        repo_id,
        profile=profile,
        now=now,
        preserve_existing=preserve_existing,
    )


def clear_failed_checkpoint(hub_cache: Path, repo_id: str, *, profile: str = "") -> None:
    """Remove a checkpoint repo (or one profile's failure) from the failed ledger after a passing run."""
    if not repo_id or not hub_cache.is_dir():
        return
    _clear_ledger_entry(hub_cache, FAILED_CHECKPOINTS_LEDGER, repo_id, profile=profile)


def is_failed_checkpoint(hub_cache: Path, repo_id: str) -> bool:
    """True when ``repo_id`` still has an outstanding failed entry in ``hub_cache``'s failure ledger."""
    if not repo_id or not hub_cache.is_dir():
        return False
    return repo_id in _read_failure_ledger(hub_cache, FAILED_CHECKPOINTS_LEDGER)


def has_failed_ledger_entries(root: Path, filename: str) -> bool:
    return bool(_read_failure_ledger(root, filename))


def policies(environment: Environment) -> tuple[str, str]:
    configured = environment.values.get("retention") or {}
    unknown = set(configured) - {"bundle", "hf_cache", "temporary_files", *_FAILED_LIMIT_KEYS}
    if unknown:
        raise ConfigError(f"unknown retention options: {', '.join(sorted(unknown))}")
    bundle, hf_cache = configured.get("bundle", "retain"), configured.get("hf_cache", "retain")
    if bundle not in BUNDLE_POLICIES:
        raise ConfigError(f"retention.bundle must be one of {', '.join(BUNDLE_POLICIES)}")
    if hf_cache not in HF_CACHE_POLICIES:
        raise ConfigError(f"retention.hf_cache must be one of {', '.join(HF_CACHE_POLICIES)}")
    if hf_cache != "retain" and not environment.values.get("hf_hub_cache"):
        raise ConfigError("retention.hf_cache requires hf_hub_cache (the checkpoint cache to manage)")
    if configured.get("temporary_files", "retain") not in TEMPORARY_POLICIES:
        raise ConfigError(f"retention.temporary_files must be one of {', '.join(TEMPORARY_POLICIES)}")
    for key in ("failed_bundle_budget_bytes", "failed_hf_budget_bytes"):
        value = configured.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ConfigError(f"retention.{key} must be a non-negative integer")
    for key in ("failed_bundle_ttl_seconds", "failed_hf_ttl_seconds"):
        value = configured.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0):
            raise ConfigError(f"retention.{key} must be a non-negative number")
    return bundle, hf_cache


def failed_limits(environment: Environment) -> dict[str, int | float | None]:
    configured = environment.values.get("retention") or {}
    return {key: configured.get(key) for key in _FAILED_LIMIT_KEYS}


def should_delete_bundle(policy: str, category: str, built: bool = False) -> bool:
    """``built``: this run built the bundle (it did not exist before)."""
    if category in ("error", "build-failed", "smoke-fail"):
        return False
    return (policy == "delete_unless_error" or (policy == "delete_on_pass" and category == "pass")
            or (policy == "delete_built_unless_error" and built))


def _size(path: Path) -> int:
    return sum(item.lstat().st_size for item in path.rglob("*") if item.is_file() and not item.is_symlink())


def _dir_size_and_mtime(path: Path) -> tuple[int, float]:
    total = 0
    try:
        latest = path.lstat().st_mtime
    except OSError:
        latest = 0.0
    for root_dir, _, files in os.walk(path, followlinks=False):
        for fname in files:
            fp = Path(root_dir) / fname
            try:
                st = fp.lstat()
            except OSError:
                continue
            if not fp.is_symlink():
                total += st.st_size
            if st.st_mtime > latest:
                latest = st.st_mtime
    return total, latest


_SKIP_SYMLINK_SCAN_DIRS = frozenset({"site-packages", "dist-packages", "__pycache__", ".git"})


def scan_symlink_targets(roots: Sequence[Path]) -> tuple[set[Path], list[str]]:
    """Collect resolved targets (and their ancestor directories) of every live symlink under ``roots``,
    plus any scan errors that prevented complete traversal (such as unreadable directories).

    Follows directory symlinks with ``(st_dev, st_ino)`` cycle detection so relocated reference
    environments (e.g. a PersonaPlex venv symlinked into ``reference_env_root``) still protect every
    checkpoint symlink inside them, while skipping Python package trees for speed.
    """
    protected: set[Path] = set()
    errors: list[str] = []
    visited_dirs: set[tuple[int, int]] = set()

    def _record_link(candidate: Path, current_path: Path) -> Path | None:
        try:
            raw_link = Path(os.readlink(candidate))
        except OSError as error:
            errors.append(f"{type(error).__name__}: {error}")
            return None
        first_hop = raw_link if raw_link.is_absolute() else (current_path / raw_link)
        anchors = [Path(os.path.normpath(str(first_hop)))]
        target: Path | None = None
        try:
            target = candidate.resolve(strict=True)
        except OSError as error:
            if error.errno != errno.ENOENT:
                errors.append(f"{type(error).__name__}: {error}")
        else:
            anchors.insert(0, target)
        for anchor in anchors:
            protected.add(anchor)
            for parent in anchor.parents:
                if parent == parent.parent:
                    break
                protected.add(parent)
        return target

    for root in roots:
        if root is None:
            continue
        try:
            root_exists = root.exists() or root.is_symlink()
        except OSError as error:
            errors.append(f"{type(error).__name__}: {error}")
            continue
        if not root_exists:
            continue
        try:
            resolved_root = root.resolve(strict=True)
        except OSError as error:
            if error.errno != errno.ENOENT:
                errors.append(f"{type(error).__name__}: {error}")
            continue
        if not resolved_root.is_dir():
            continue
        try:
            root_st = resolved_root.stat()
        except OSError as error:
            errors.append(f"{type(error).__name__}: {error}")
            continue
        stack: list[Path] = []
        root_key = (root_st.st_dev, root_st.st_ino)
        if root_key not in visited_dirs:
            visited_dirs.add(root_key)
            stack.append(resolved_root)
        while stack:
            current_path = stack.pop()
            try:
                with os.scandir(current_path) as it:
                    entries = list(it)
            except OSError as error:
                errors.append(f"{type(error).__name__}: {error}")
                continue
            for entry in entries:
                candidate = Path(entry.path)
                try:
                    is_link = entry.is_symlink()
                except OSError as error:
                    errors.append(f"{type(error).__name__}: {error}")
                    continue
                if is_link:
                    target = _record_link(candidate, current_path)
                    if target is None or entry.name in _SKIP_SYMLINK_SCAN_DIRS:
                        continue
                    try:
                        st = target.stat()
                    except OSError as error:
                        if error.errno != errno.ENOENT:
                            errors.append(f"{type(error).__name__}: {error}")
                        continue
                    if os.path.isdir(target):
                        dir_key = (st.st_dev, st.st_ino)
                        if dir_key not in visited_dirs:
                            visited_dirs.add(dir_key)
                            stack.append(target)
                    continue
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError as error:
                    errors.append(f"{type(error).__name__}: {error}")
                    continue
                if is_dir and entry.name not in _SKIP_SYMLINK_SCAN_DIRS:
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError as error:
                        errors.append(f"{type(error).__name__}: {error}")
                        continue
                    dir_key = (st.st_dev, st.st_ino)
                    if dir_key not in visited_dirs:
                        visited_dirs.add(dir_key)
                        stack.append(candidate)
    return protected, errors


def collect_symlink_targets(roots: Sequence[Path]) -> set[Path]:
    """Collect resolved targets (and their ancestor directories) of every live symlink under ``roots``."""
    protected, _ = scan_symlink_targets(roots)
    return protected


def _is_protected(path: Path, protected: set[Path]) -> bool:
    if not protected:
        return False
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    return resolved in protected or path in protected


def _is_small_diagnostic(path: Path, size: int) -> bool:
    return path.suffix.lower() in _DIAGNOSTIC_SUFFIXES and size <= _DIAGNOSTIC_MAX_BYTES


def _evict_heavy_bundle_files(
    directory: Path,
    protected: set[Path],
    *,
    allowed_rels: set[str] | None = None,
) -> int:
    """Remove large/binary artifacts inside a failed bundle directory while retaining small diagnostic files
    (and untouched pre-existing files when ``allowed_rels`` scopes eviction to files created/replaced by a run)."""
    freed = 0
    for root_dir, _, files in os.walk(directory, followlinks=False):
        for fname in sorted(files):
            fp = Path(root_dir) / fname
            if fp.is_symlink() or _is_protected(fp, protected):
                continue
            rel = str(fp.relative_to(directory))
            if allowed_rels is not None and rel not in allowed_rels:
                continue
            try:
                st = fp.lstat()
            except OSError:
                continue
            if _is_small_diagnostic(fp, st.st_size):
                continue
            if fp.suffix.lower() in _HEAVY_SUFFIXES or st.st_size > _DIAGNOSTIC_MAX_BYTES:
                try:
                    fp.unlink()
                    freed += st.st_size
                except OSError:
                    continue
    return freed


def delete_bundle(environment: Environment, model: Mapping[str, Any]) -> dict[str, Any]:
    """Remove the model's directory under bundle_root (the bundle and its build receipt)."""
    root = environment.path("bundle_root").resolve()
    directory = (root / model["candidate"]["bundle"]).parent
    if directory.is_symlink():
        raise ConfigError(f"bundle directory must not be a symlink: {directory}")
    directory = directory.resolve()
    if directory == root or not directory.is_relative_to(root):
        raise ConfigError(f"bundle {model['candidate']['bundle']!r} is not a model directory under {root}")
    if not directory.is_dir():
        return {"status": "absent", "path": str(directory)}
    size = _size(directory)
    shutil.rmtree(directory)
    return {"status": "deleted", "path": str(directory), "bytes": size}


def delete_checkpoint(
    hub_cache: Path,
    repo_id: str,
    *,
    protected_roots: Sequence[Path] = (),
    _protected_targets: set[Path] | None = None,
    _scan_errors: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Remove one model repository (all revisions) from a Hugging Face hub cache unless a live symlink under
    ``protected_roots`` references files inside it or the protection scan was incomplete."""
    if not _REPO_ID.match(repo_id) or ".." in repo_id:
        raise ConfigError(f"not a Hugging Face model id: {repo_id!r}")
    folder = "models--" + repo_id.replace("/", "--")
    directory = hub_cache / folder
    locks = hub_cache / ".locks" / folder
    root = hub_cache.resolve()
    if (directory.is_symlink() or locks.is_symlink() or not directory.resolve().is_relative_to(root)
            or not locks.resolve().is_relative_to(root)):
        raise ConfigError(f"checkpoint cache entry must not be a symlink: {repo_id}")
    if not directory.is_dir():
        return {"status": "absent", "repo": repo_id}
    if _protected_targets is not None:
        protected = _protected_targets
        scan_errors = list(_scan_errors or ())
    elif protected_roots:
        protected, scan_errors = scan_symlink_targets(protected_roots)
    else:
        protected, scan_errors = set(), []
    if scan_errors:
        return {
            "status": "protected",
            "repo": repo_id,
            "reason": f"incomplete symlink scan under protected roots: {scan_errors[0]}",
        }
    if protected and _is_protected(directory, protected):
        return {
            "status": "protected",
            "repo": repo_id,
            "reason": "referenced by live symlink under protected roots",
        }
    size = _size(directory)
    shutil.rmtree(directory)
    shutil.rmtree(locks, ignore_errors=True)
    return {"status": "deleted", "repo": repo_id, "bytes": size}


def _resolve_bundle_dir(root: Path, rel: str) -> Path | None:
    if not rel or rel in (".", ".."):
        return None
    candidate = root / rel
    if candidate.is_symlink() or not candidate.is_dir():
        return None
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if resolved == root or not resolved.is_relative_to(root):
        return None
    return resolved


def prune_failed_bundles(
    bundle_root: Path,
    failed_bundles: Sequence[str],
    *,
    budget_bytes: int | None = None,
    ttl_seconds: float | None = None,
    protected_roots: Sequence[Path] = (),
    active_bundles: Sequence[str] = (),
    owned_files: Mapping[str, Sequence[str]] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Enforce byte-budget and/or TTL bounds on failed bundles while keeping small diagnostics intact."""
    if budget_bytes is None and ttl_seconds is None:
        return {"evicted": [], "protected_skipped": [], "reclaimed_bytes": 0}
    root = bundle_root.resolve()
    if not root.is_dir():
        return {"evicted": [], "protected_skipped": [], "reclaimed_bytes": 0}
    now_ts = time.time() if now is None else float(now)
    active_paths = {
        p for rel in active_bundles
        if (p := _resolve_bundle_dir(root, rel)) is not None
    }
    active_names = {rel for rel in active_bundles if rel}
    external_roots: list[Path] = []
    for r in protected_roots:
        if r is None:
            continue
        try:
            if r.resolve() == root:
                continue
        except OSError:
            pass
        external_roots.append(r)
    protected, scan_errors = scan_symlink_targets(external_roots)

    ledger = _read_failure_ledger(root, FAILED_BUNDLES_LEDGER)
    ledger_dirty = False
    explicit_dirs: set[Path] = set()
    candidate_dirs: dict[Path, str] = {}
    for rel in failed_bundles:
        resolved = _resolve_bundle_dir(root, rel)
        if resolved is not None:
            candidate_dirs[resolved] = str(resolved.relative_to(root))
            explicit_dirs.add(resolved)
    for rel in list(ledger.keys()):
        resolved = _resolve_bundle_dir(root, rel)
        if resolved is not None:
            label = str(resolved.relative_to(root))
            entry_meta = ledger.get(rel) or {}
            entry_owned = entry_meta.get("owned_files") if isinstance(entry_meta.get("owned_files"), list) else None
            # Verify persisted failure ledger entries still match the exact failed bundle artifact;
            # a replacement bundle invalidates the stale ledger entry and must never be evicted.
            if resolved not in explicit_dirs and not _fingerprint_matches(
                resolved, entry_meta.get("artifact_fingerprint"), owned_files=entry_owned
            ):
                ledger.pop(rel, None)
                ledger_dirty = True
                continue
            candidate_dirs[resolved] = label
        else:
            ledger.pop(rel, None)
            ledger_dirty = True

    if scan_errors:
        if ledger_dirty:
            _write_failure_ledger(root, FAILED_BUNDLES_LEDGER, ledger)
        return {
            "evicted": [],
            "protected_skipped": sorted(candidate_dirs.values()),
            "reclaimed_bytes": 0,
            "scan_errors": scan_errors,
        }

    candidates: list[tuple[float, int, str, Path, set[str] | None]] = []
    protected_skipped: list[str] = []
    for entry, label in sorted(candidate_dirs.items(), key=lambda item: item[1]):
        if entry in active_paths or label in active_names or entry.name in active_names:
            protected_skipped.append(label)
            continue
        if _is_protected(entry, protected):
            protected_skipped.append(label)
            continue
        ledger_entry = ledger.get(label) or {}
        allowed: set[str] | None = None
        if owned_files and label in owned_files:
            allowed = {str(r) for r in owned_files[label] if isinstance(r, str) and r}
        elif isinstance(ledger_entry.get("owned_files"), list):
            allowed = {str(r) for r in ledger_entry["owned_files"] if isinstance(r, str) and r}
        size, mtime = _dir_size_and_mtime(entry)
        if allowed is not None:
            heavy = _bundle_artifact_fingerprint(entry)["heavy"]
            size = sum(int(meta["size"]) for rel, meta in heavy.items() if rel in allowed)
        recorded_ts = ledger_entry.get("failed_at")
        effective_ts = float(recorded_ts) if isinstance(recorded_ts, (int, float)) else mtime
        candidates.append((effective_ts, size, label, entry, allowed))

    candidates.sort(key=lambda row: (row[0], row[2]))
    total_bytes = sum(size for _, size, _, _, _ in candidates)
    reclaimed = 0
    evicted: list[str] = []
    for mtime, size, label, entry, allowed in candidates:
        expired = ttl_seconds is not None and (now_ts - mtime) >= float(ttl_seconds)
        over_budget = budget_bytes is not None and total_bytes > int(budget_bytes)
        if not expired and not over_budget:
            continue
        freed = _evict_heavy_bundle_files(entry, protected, allowed_rels=allowed)
        if freed > 0:
            reclaimed += freed
            total_bytes = max(0, total_bytes - freed)
            evicted.append(label)
            if label in ledger:
                ledger.pop(label, None)
                ledger_dirty = True
    if ledger_dirty:
        _write_failure_ledger(root, FAILED_BUNDLES_LEDGER, ledger)
    return {"evicted": evicted, "protected_skipped": protected_skipped, "reclaimed_bytes": reclaimed}


def prune_failed_checkpoints(
    hub_cache: Path,
    failed_repos: Sequence[str],
    *,
    budget_bytes: int | None = None,
    ttl_seconds: float | None = None,
    protected_roots: Sequence[Path] = (),
    active_repos: Sequence[str] = (),
    now: float | None = None,
) -> dict[str, Any]:
    """Enforce byte-budget and/or TTL bounds on positively identified failed HF model checkpoints.

    Never touches active repositories, symlink-referenced repositories, or ``datasets--*`` entries.
    """
    if budget_bytes is None and ttl_seconds is None:
        return {"evicted": [], "protected_skipped": [], "reclaimed_bytes": 0}
    root = hub_cache.resolve()
    if not root.is_dir():
        return {"evicted": [], "protected_skipped": [], "reclaimed_bytes": 0}
    now_ts = time.time() if now is None else float(now)
    active = set(active_repos)
    protected, scan_errors = scan_symlink_targets(protected_roots)

    ledger = _read_failure_ledger(root, FAILED_CHECKPOINTS_LEDGER)
    ledger_dirty = False
    candidates: list[tuple[float, int, str, Path]] = []
    protected_skipped: list[str] = []
    for repo in sorted(set(failed_repos) | set(ledger.keys())):
        if not _REPO_ID.match(repo) or ".." in repo:
            continue
        if repo in active:
            protected_skipped.append(repo)
            continue
        folder = "models--" + repo.replace("/", "--")
        directory = hub_cache / folder
        if directory.is_symlink() or not directory.is_dir():
            if repo in ledger:
                ledger.pop(repo, None)
                ledger_dirty = True
            continue
        if not directory.resolve().is_relative_to(root):
            continue
        if scan_errors or _is_protected(directory, protected):
            protected_skipped.append(repo)
            continue
        size, mtime = _dir_size_and_mtime(directory)
        recorded_ts = (ledger.get(repo) or {}).get("failed_at")
        effective_ts = float(recorded_ts) if isinstance(recorded_ts, (int, float)) else mtime
        candidates.append((effective_ts, size, repo, directory))

    if scan_errors:
        if ledger_dirty:
            _write_failure_ledger(root, FAILED_CHECKPOINTS_LEDGER, ledger)
        return {
            "evicted": [],
            "protected_skipped": sorted(set(protected_skipped)),
            "reclaimed_bytes": 0,
            "scan_errors": scan_errors,
        }

    candidates.sort(key=lambda row: (row[0], row[2]))
    total_bytes = sum(size for _, size, _, _ in candidates)
    reclaimed = 0
    evicted: list[str] = []
    for mtime, size, repo, _ in candidates:
        expired = ttl_seconds is not None and (now_ts - mtime) >= float(ttl_seconds)
        over_budget = budget_bytes is not None and total_bytes > int(budget_bytes)
        if not expired and not over_budget:
            continue
        receipt = delete_checkpoint(
            hub_cache,
            repo,
            protected_roots=protected_roots,
            _protected_targets=protected,
            _scan_errors=scan_errors,
        )
        if receipt.get("status") == "deleted":
            freed = int(receipt.get("bytes") or 0)
            reclaimed += freed
            total_bytes = max(0, total_bytes - freed)
            evicted.append(repo)
            if repo in ledger:
                ledger.pop(repo, None)
                ledger_dirty = True
        elif receipt.get("status") == "protected":
            protected_skipped.append(repo)
    if ledger_dirty:
        _write_failure_ledger(root, FAILED_CHECKPOINTS_LEDGER, ledger)
    return {"evicted": evicted, "protected_skipped": protected_skipped, "reclaimed_bytes": reclaimed}


def cleanup_temporary(environment: Environment, out: Path, category: str) -> dict[str, Any]:
    """Delete generated request files only after scoring and server shutdown; never reports or raw exports."""
    policies(environment)
    policy = (environment.values.get("retention") or {}).get("temporary_files", "retain")
    receipt: dict[str, Any] = {"policy": policy, "status": "retained", "bytes": 0, "paths": []}
    if not should_delete_bundle(policy, category):
        return receipt
    root = out.resolve()
    work = out / "artifacts"
    paths = sorted(work.rglob("scratch")) if work.is_dir() else []
    # Validate every target before deleting any. A symlink may name shared weights or another run.
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ConfigError(f"unsafe scratch directory: {path}")
    for path in paths:
        if not path.is_dir():
            continue
        # The worker also writes startup diagnostics beside its per-request files.
        for log in path.rglob("*.log"):
            if log.is_file() and not log.is_symlink():
                target = path.parent / log.relative_to(path)
                if not target.resolve().is_relative_to(root):
                    raise ConfigError(f"unsafe diagnostic log path: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(log, target)
        receipt["bytes"] += _size(path)
        shutil.rmtree(path)
        receipt["paths"].append(str(path.relative_to(out)))
    receipt["status"] = "deleted" if receipt["paths"] else "absent"
    receipt["media_recheck"] = "regenerate" if receipt["paths"] else "available"
    return receipt
