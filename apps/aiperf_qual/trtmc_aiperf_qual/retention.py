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
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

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


@contextmanager
def _ledger_lock(root: Path, filename: str) -> Iterator[bool]:
    """Acquire an exclusive advisory lock around failure-ledger read-modify-write transitions."""
    if not root.is_dir():
        yield False
        return
    lock_path = root / f".{filename}.lock"
    fd: int | None = None
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        yield False
        return
    try:
        yield True
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def _mutate_ledger(
    root: Path,
    filename: str,
    mutator: Callable[[dict[str, dict[str, Any]]], bool],
) -> bool:
    with _ledger_lock(root, filename) as locked:
        if not locked:
            return False
        entries = _read_failure_ledger(root, filename)
        if not mutator(entries):
            return False
        return _write_failure_ledger(root, filename, entries)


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


def bundle_fingerprint_matches(
    directory: Path,
    recorded: Any,
    *,
    owned_files: Sequence[str] | None = None,
) -> bool:
    """True when ``directory`` still contains the recorded failed bundle artifact(s) without replacement."""
    return _fingerprint_matches(directory, recorded, owned_files=owned_files)


def _checkpoint_artifact_fingerprint(directory: Path) -> dict[str, Any]:
    """Snapshot files, internal symlinks, and subdirectories of an HF hub cache repo directory so a
    stale failure entry from an older revision can never expire a freshly downloaded snapshot."""
    files: dict[str, dict[str, int]] = {}
    links: dict[str, str] = {}
    dirs: list[str] = []
    if not directory.is_dir() or directory.is_symlink():
        return {"files": files, "links": links, "dirs": dirs}
    for root_dir, dirnames, filenames in os.walk(directory, followlinks=False):
        dirnames.sort()
        root_p = Path(root_dir)
        for dname in dirnames:
            dp = root_p / dname
            rel = str(dp.relative_to(directory))
            if dp.is_symlink():
                try:
                    links[rel] = os.readlink(dp)
                except OSError:
                    continue
            else:
                dirs.append(rel)
        for fname in sorted(filenames):
            fp = root_p / fname
            rel = str(fp.relative_to(directory))
            if fp.is_symlink():
                try:
                    links[rel] = os.readlink(fp)
                except OSError:
                    continue
                continue
            try:
                st = fp.lstat()
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                files[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "ino": st.st_ino}
    dirs.sort()
    return {"files": files, "links": links, "dirs": dirs}


def checkpoint_artifact_fingerprint(hub_cache: Path, repo_id: str) -> dict[str, Any] | None:
    """Public snapshot of one HF hub cache repo's current on-disk revision/blob state."""
    if not _REPO_ID.match(repo_id) or ".." in repo_id or not hub_cache.is_dir():
        return None
    directory = hub_cache / ("models--" + repo_id.replace("/", "--"))
    if directory.is_symlink() or not directory.is_dir():
        return None
    try:
        if not directory.resolve().is_relative_to(hub_cache.resolve()):
            return None
    except (OSError, RuntimeError):
        return None
    fp = _checkpoint_artifact_fingerprint(directory)
    return fp if (fp["files"] or fp["links"] or fp["dirs"]) else None


def checkpoint_fingerprint_matches(hub_cache: Path, repo_id: str, recorded: Any) -> bool:
    """True when ``repo_id`` under ``hub_cache`` still matches ``recorded`` with no newer snapshots/files."""
    if not isinstance(recorded, Mapping):
        return False
    current = checkpoint_artifact_fingerprint(hub_cache, repo_id)
    if current is None:
        return False
    return current == {
        "files": dict(recorded.get("files") or {}),
        "links": dict(recorded.get("links") or {}),
        "dirs": list(recorded.get("dirs") or []),
    }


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
    def _apply(entries: dict[str, dict[str, Any]]) -> bool:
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
        return True

    _mutate_ledger(root, filename, _apply)


def _clear_ledger_entry(root: Path, filename: str, key: str, *, profile: str = "") -> None:
    def _apply(entries: dict[str, dict[str, Any]]) -> bool:
        existing = entries.get(key)
        if existing is None:
            return False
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
                    return True
        entries.pop(key, None)
        return True

    _mutate_ledger(root, filename, _apply)


def record_failed_bundle(
    bundle_root: Path,
    bundle_rel: str,
    *,
    profile: str = "",
    now: float | None = None,
    owned_files: Sequence[str] | None = None,
    artifact_fingerprint: Mapping[str, Any] | None = None,
    built: bool | None = None,
    preserve_existing: bool = False,
) -> None:
    """Persist a failed bundle directory and its artifact fingerprint in ``bundle_root`` so budgets and TTL
    survive across campaigns without ever evicting a later replacement bundle or untouched pre-existing weights."""
    if not bundle_rel or bundle_rel in (".", "..") or not bundle_root.is_dir():
        return
    root = bundle_root.resolve()
    resolved = _resolve_bundle_dir(root, bundle_rel)
    if resolved is None:
        return
    canonical_rel = str(resolved.relative_to(root))

    def _apply(entries: dict[str, dict[str, Any]]) -> bool:
        fingerprint = _bundle_artifact_fingerprint(resolved)
        if not fingerprint["heavy"]:
            return False
        if artifact_fingerprint is not None and not _fingerprint_matches(
            resolved, artifact_fingerprint, owned_files=owned_files
        ):
            return False
        existing = entries.get(canonical_rel) or entries.get(bundle_rel) or {}
        existing_fp = existing.get("artifact_fingerprint")
        existing_heavy = existing_fp.get("heavy") if isinstance(existing_fp, Mapping) else None
        existing_matches_cur = bool(
            isinstance(existing_fp, Mapping)
            and _fingerprint_matches(
                resolved,
                existing_fp,
                owned_files=existing.get("owned_files") if isinstance(existing.get("owned_files"), list) else None,
            )
        )
        profiles = [p for p in (existing.get("profiles") or []) if isinstance(p, str) and p] if existing_matches_cur else []
        if existing_matches_cur and existing.get("profile") and existing["profile"] not in profiles:
            profiles.append(str(existing["profile"]))
        if profile and profile not in profiles:
            profiles.append(profile)
        ts = time.time() if now is None else float(now)
        existing_ts = existing.get("failed_at")
        if preserve_existing and existing_matches_cur and isinstance(existing_ts, (int, float)):
            ts = min(float(existing_ts), ts)
        entry: dict[str, Any] = {
            "failed_at": ts,
            "profile": profile or (profiles[-1] if profiles else ""),
            "profiles": profiles,
            "artifact_fingerprint": fingerprint,
        }
        rec_heavy = artifact_fingerprint.get("heavy") if isinstance(artifact_fingerprint, Mapping) else None
        if owned_files is not None:
            owned_ids: dict[str, dict[str, int]] = {}
            for raw_rel in owned_files:
                if not isinstance(raw_rel, str) or raw_rel not in fingerprint["heavy"]:
                    continue
                if isinstance(rec_heavy, Mapping) and rec_heavy.get(raw_rel) != fingerprint["heavy"][raw_rel]:
                    continue
                owned_ids[raw_rel] = dict(fingerprint["heavy"][raw_rel])
            if (preserve_existing and isinstance(existing.get("owned_files"), list)
                    and isinstance(existing_heavy, Mapping)):
                prev_owned_ids = existing.get("owned_identities")
                for raw_r in existing["owned_files"]:
                    rs = str(raw_r)
                    if rs not in fingerprint["heavy"]:
                        continue
                    prev_meta = (
                        prev_owned_ids.get(rs)
                        if isinstance(prev_owned_ids, Mapping) and rs in prev_owned_ids
                        else existing_heavy.get(rs)
                    )
                    if prev_meta == fingerprint["heavy"][rs]:
                        owned_ids[rs] = dict(fingerprint["heavy"][rs])
            if not owned_ids:
                return False
            entry["owned_files"] = sorted(owned_ids.keys())
            entry["owned_identities"] = owned_ids
        if built is not None:
            effective_built = bool(built)
            if preserve_existing and existing_matches_cur and existing.get("built") is True and built is True:
                effective_built = True
            entry["built"] = effective_built
        elif preserve_existing and existing_matches_cur and isinstance(existing.get("built"), bool):
            entry["built"] = bool(existing["built"])
        if bundle_rel != canonical_rel:
            entries.pop(bundle_rel, None)
        entries[canonical_rel] = entry
        return True

    _mutate_ledger(root, FAILED_BUNDLES_LEDGER, _apply)


def clear_failed_bundle(bundle_root: Path, bundle_rel: str, *, profile: str = "") -> None:
    """Remove a bundle directory (or one profile's failure) from the failed ledger after a passing run."""
    if not bundle_rel or not bundle_root.is_dir():
        return
    root = bundle_root.resolve()
    resolved = _resolve_bundle_dir(root, bundle_rel)
    canonical_rel = str(resolved.relative_to(root)) if resolved is not None else bundle_rel
    _clear_ledger_entry(root, FAILED_BUNDLES_LEDGER, canonical_rel, profile=profile)
    if canonical_rel != bundle_rel:
        _clear_ledger_entry(root, FAILED_BUNDLES_LEDGER, bundle_rel, profile=profile)


def record_failed_checkpoint(
    hub_cache: Path,
    repo_id: str,
    *,
    profile: str = "",
    now: float | None = None,
    artifact_fingerprint: Mapping[str, Any] | None = None,
    preserve_existing: bool = False,
) -> None:
    """Persist a failed HF checkpoint repo and its artifact fingerprint in ``hub_cache`` so budgets and TTL
    survive across campaigns without letting an old failure expire a freshly populated revision."""
    if not _REPO_ID.match(repo_id) or ".." in repo_id or not hub_cache.is_dir():
        return
    root = hub_cache.resolve()
    directory = root / ("models--" + repo_id.replace("/", "--"))
    if directory.is_symlink() or not directory.is_dir():
        return
    try:
        if not directory.resolve().is_relative_to(root):
            return
    except (OSError, RuntimeError):
        return
    cur_fp = _checkpoint_artifact_fingerprint(directory)
    if artifact_fingerprint is not None:
        expected_fp = {
            "files": dict(artifact_fingerprint.get("files") or {}),
            "links": dict(artifact_fingerprint.get("links") or {}),
            "dirs": list(artifact_fingerprint.get("dirs") or []),
        }
        if cur_fp != expected_fp:
            return
    elif preserve_existing and now is not None:
        # Legacy resumed failure without a saved fingerprint: never apply an older failure timestamp
        # to a checkpoint directory whose files were updated after that failure.
        _, latest_mtime = _dir_size_and_mtime(directory)
        if latest_mtime > float(now) + 1.0:
            return

    def _apply(entries: dict[str, dict[str, Any]]) -> bool:
        existing = entries.get(repo_id) or {}
        existing_fp = existing.get("artifact_fingerprint")
        same_artifact = bool(isinstance(existing_fp, Mapping) and existing_fp == cur_fp)
        profiles = [p for p in (existing.get("profiles") or []) if isinstance(p, str) and p] if same_artifact else []
        if same_artifact and existing.get("profile") and existing["profile"] not in profiles:
            profiles.append(str(existing["profile"]))
        if profile and profile not in profiles:
            profiles.append(profile)
        ts = time.time() if now is None else float(now)
        existing_ts = existing.get("failed_at")
        if preserve_existing and same_artifact and isinstance(existing_ts, (int, float)):
            ts = min(float(existing_ts), ts)
        entries[repo_id] = {
            "failed_at": ts,
            "profile": profile or (profiles[-1] if profiles else ""),
            "profiles": profiles,
            "artifact_fingerprint": cur_fp,
        }
        return True

    _mutate_ledger(root, FAILED_CHECKPOINTS_LEDGER, _apply)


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


def scan_symlink_targets_with_sources(roots: Sequence[Path]) -> tuple[dict[Path, set[Path]], list[str]]:
    """Collect resolved targets (and their ancestor directories) mapped to the symlink paths referencing them,
    plus any scan errors that prevented complete traversal (such as unreadable directories or symlink loops).

    Follows directory symlinks with ``(st_dev, st_ino)`` cycle detection and scans every subdirectory
    (including ``site-packages`` / ``dist-packages``) so live links inside reference environments or other
    bundles can never be missed.
    """
    protected: dict[Path, set[Path]] = {}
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
        except RuntimeError as error:
            errors.append(f"{type(error).__name__}: {error}")
        else:
            anchors.insert(0, target)
        for anchor in anchors:
            protected.setdefault(anchor, set()).add(candidate)
            for parent in anchor.parents:
                if parent == parent.parent:
                    break
                protected.setdefault(parent, set()).add(candidate)
        return target

    for root in roots:
        if root is None:
            continue
        try:
            root_exists = root.exists() or root.is_symlink()
        except (OSError, RuntimeError) as error:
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
        except RuntimeError as error:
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
                    if target is None:
                        continue
                    try:
                        st = target.stat()
                    except OSError as error:
                        if error.errno != errno.ENOENT:
                            errors.append(f"{type(error).__name__}: {error}")
                        continue
                    if stat.S_ISDIR(st.st_mode):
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
                if is_dir:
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


def scan_symlink_targets(roots: Sequence[Path]) -> tuple[set[Path], list[str]]:
    """Collect resolved targets (and their ancestor directories) of every live symlink under ``roots``,
    plus any scan errors that prevented complete traversal (such as unreadable directories or symlink loops).
    """
    target_map, errors = scan_symlink_targets_with_sources(roots)
    return set(target_map.keys()), errors


def collect_symlink_targets(roots: Sequence[Path]) -> set[Path]:
    """Collect resolved targets (and their ancestor directories) of every live symlink under ``roots``."""
    protected, _ = scan_symlink_targets(roots)
    return protected


def _is_protected(path: Path, protected: set[Path]) -> bool:
    if not protected:
        return False
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        resolved = path
    return resolved in protected or path in protected


def _is_small_diagnostic(path: Path, size: int) -> bool:
    return path.suffix.lower() in _DIAGNOSTIC_SUFFIXES and size <= _DIAGNOSTIC_MAX_BYTES


def _open_dir_nofollow_from_root(root: Path, directory: Path) -> int | None:
    """Open ``directory`` step-by-step from ``root`` with ``O_DIRECTORY | O_NOFOLLOW`` so a concurrent
    symlink swap at any intermediate or leaf component can never escape ``root``."""
    try:
        rel = directory.relative_to(root)
    except ValueError:
        return None
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        cur_fd = os.open(str(root), flags)
    except OSError:
        return None
    for part in rel.parts:
        try:
            next_fd = os.open(part, flags, dir_fd=cur_fd)
        except OSError:
            try:
                os.close(cur_fd)
            except OSError:
                pass
            return None
        try:
            os.close(cur_fd)
        except OSError:
            pass
        cur_fd = next_fd
    return cur_fd


def _evict_heavy_bundle_files(
    directory: Path,
    protected: set[Path],
    *,
    allowed_rels: set[str] | None = None,
    allowed_identities: Mapping[str, Mapping[str, int]] | None = None,
    bundle_root: Path | None = None,
    excluded_dirs: set[Path] | None = None,
) -> int:
    """Remove large/binary artifacts inside a failed bundle directory via ``dir_fd`` + ``O_NOFOLLOW``
    so concurrent directory-to-symlink swaps can never unlink files outside ``bundle_root``."""
    root = (bundle_root if bundle_root is not None else directory.parent).resolve()
    try:
        resolved_dir = directory.resolve()
    except (OSError, RuntimeError):
        return 0
    if resolved_dir == root or not resolved_dir.is_relative_to(root):
        return 0
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    start_fd = _open_dir_nofollow_from_root(root, resolved_dir)
    if start_fd is None:
        return 0
    freed = 0
    excluded = excluded_dirs or set()

    def _walk_fd(cur_fd: int, cur_path: Path, rel_prefix: Path) -> None:
        nonlocal freed
        try:
            names = sorted(os.listdir(cur_fd))
        except OSError:
            return
        for name in names:
            try:
                st = os.stat(name, dir_fd=cur_fd, follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode):
                continue
            child_path = cur_path / name
            child_rel = rel_prefix / name if rel_prefix != Path(".") else Path(name)
            if stat.S_ISDIR(st.st_mode):
                if child_path in excluded or _is_protected(child_path, protected):
                    continue
                try:
                    sub_fd = os.open(name, dir_flags, dir_fd=cur_fd)
                except OSError:
                    continue
                try:
                    _walk_fd(sub_fd, child_path, child_rel)
                finally:
                    try:
                        os.close(sub_fd)
                    except OSError:
                        pass
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if _is_protected(child_path, protected):
                continue
            rel_str = str(child_rel)
            if allowed_rels is not None and rel_str not in allowed_rels:
                continue
            if allowed_identities is not None:
                expected = allowed_identities.get(rel_str)
                if expected is not None and (
                    int(expected.get("size", -1)) != st.st_size
                    or int(expected.get("mtime_ns", -1)) != st.st_mtime_ns
                    or int(expected.get("ino", -1)) != st.st_ino
                ):
                    continue
            if _is_small_diagnostic(child_path, st.st_size):
                continue
            if child_path.suffix.lower() in _HEAVY_SUFFIXES or st.st_size > _DIAGNOSTIC_MAX_BYTES:
                try:
                    os.unlink(name, dir_fd=cur_fd)
                    freed += st.st_size
                except OSError:
                    continue

    try:
        _walk_fd(start_fd, resolved_dir, Path("."))
    finally:
        try:
            os.close(start_fd)
        except OSError:
            pass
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
    try:
        if candidate.is_symlink() or not candidate.is_dir():
            return None
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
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
    built_only: bool = False,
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
    scan_roots: list[Path] = []
    seen_roots: set[Path] = set()
    for r in (*protected_roots, root):
        if r is None:
            continue
        try:
            rr = r.resolve()
        except (OSError, RuntimeError):
            rr = r
        if rr not in seen_roots:
            seen_roots.add(rr)
            scan_roots.append(r)
    target_sources, scan_errors = scan_symlink_targets_with_sources(scan_roots)

    resolved_owned: dict[Path, set[str]] = {}
    if owned_files:
        for raw_k, rels in owned_files.items():
            res_k = _resolve_bundle_dir(root, raw_k)
            if res_k is not None:
                bucket = resolved_owned.setdefault(res_k, set())
                bucket.update(str(r) for r in rels if isinstance(r, str) and r)

    ledger = _read_failure_ledger(root, FAILED_BUNDLES_LEDGER)
    stale_keys: set[str] = set()
    evicted_keys: set[str] = set()
    explicit_dirs: set[Path] = set()
    candidate_dirs: dict[Path, str] = {}
    ledger_by_dir: dict[Path, list[tuple[str, dict[str, Any]]]] = {}
    for rel in failed_bundles:
        resolved = _resolve_bundle_dir(root, rel)
        if resolved is not None:
            candidate_dirs[resolved] = str(resolved.relative_to(root))
            explicit_dirs.add(resolved)
    for rel, entry_meta in list(ledger.items()):
        resolved = _resolve_bundle_dir(root, rel)
        if resolved is not None:
            label = str(resolved.relative_to(root))
            entry_owned = entry_meta.get("owned_files") if isinstance(entry_meta.get("owned_files"), list) else None
            # Verify persisted failure ledger entries still match the exact failed bundle artifact;
            # a replacement bundle invalidates the stale ledger entry and must never be evicted.
            if resolved not in explicit_dirs and not _fingerprint_matches(
                resolved, entry_meta.get("artifact_fingerprint"), owned_files=entry_owned
            ):
                stale_keys.add(rel)
                continue
            ledger_by_dir.setdefault(resolved, []).append((rel, entry_meta))
            candidate_dirs[resolved] = label
        else:
            stale_keys.add(rel)

    def _pop_ledger_keys(keys: set[str]) -> None:
        if not keys:
            return
        def _apply(entries: dict[str, dict[str, Any]]) -> bool:
            changed = False
            for k in keys:
                if k in entries:
                    entries.pop(k, None)
                    changed = True
            return changed
        _mutate_ledger(root, FAILED_BUNDLES_LEDGER, _apply)

    if scan_errors:
        _pop_ledger_keys(stale_keys)
        return {
            "evicted": [],
            "protected_skipped": sorted(candidate_dirs.values()),
            "reclaimed_bytes": 0,
            "scan_errors": scan_errors,
        }

    candidates: list[tuple[float, int, str, Path, set[str] | None, dict[str, Mapping[str, int]] | None, set[Path], list[str]]] = []
    protected_skipped: list[str] = []
    for entry, label in sorted(candidate_dirs.items(), key=lambda item: item[1]):
        if (entry in active_paths or label in active_names or entry.name in active_names
                or any(ap.is_relative_to(entry) or entry.is_relative_to(ap) for ap in active_paths)):
            protected_skipped.append(label)
            continue
        # External symlinks (in reference_env_root OR in any other bundle directory under bundle_root)
        # protect this bundle, while symlinks living inside ``entry`` itself never self-protect it.
        entry_protected = {
            target for target, sources in target_sources.items()
            if any(not src.is_relative_to(entry) for src in sources)
        }
        if _is_protected(entry, entry_protected):
            protected_skipped.append(label)
            continue
        matched_entries = ledger_by_dir.get(entry, [])
        raw_keys = [rk for rk, _ in matched_entries]
        if built_only and entry not in explicit_dirs:
            if not any(meta.get("built") is True for _, meta in matched_entries):
                protected_skipped.append(label)
                continue
        allowed: set[str] | None = None
        allowed_identities: dict[str, Mapping[str, int]] | None = None
        if entry in resolved_owned:
            allowed = set(resolved_owned[entry])
        else:
            ledger_owned_sets = [
                meta["owned_files"] for _, meta in matched_entries
                if isinstance(meta.get("owned_files"), list)
            ]
            if ledger_owned_sets:
                allowed = {str(r) for rels in ledger_owned_sets for r in rels if isinstance(r, str) and r}
        # Collect recorded per-file stat identities from ledger entries so replacement files are never evicted.
        id_map: dict[str, Mapping[str, int]] = {}
        for _, meta in matched_entries:
            owned_ids = meta.get("owned_identities")
            fp_heavy = (meta.get("artifact_fingerprint") or {}).get("heavy") if isinstance(meta.get("artifact_fingerprint"), Mapping) else None
            if isinstance(owned_ids, Mapping):
                for rk, rm in owned_ids.items():
                    if isinstance(rk, str) and isinstance(rm, Mapping):
                        id_map[rk] = rm
            elif isinstance(fp_heavy, Mapping) and entry not in explicit_dirs:
                for rk, rm in fp_heavy.items():
                    if isinstance(rk, str) and isinstance(rm, Mapping):
                        id_map[rk] = rm
        if id_map and entry not in explicit_dirs:
            allowed_identities = id_map
        size, mtime = _dir_size_and_mtime(entry)
        if allowed is not None:
            heavy = _bundle_artifact_fingerprint(entry)["heavy"]
            size = sum(int(meta["size"]) for rel, meta in heavy.items() if rel in allowed)
        recorded_times = [
            float(meta["failed_at"]) for _, meta in matched_entries
            if isinstance(meta.get("failed_at"), (int, float))
        ]
        effective_ts = min(recorded_times) if recorded_times else mtime
        candidates.append((effective_ts, size, label, entry, allowed, allowed_identities, entry_protected, raw_keys))

    candidates.sort(key=lambda row: (row[0], row[2]))
    total_bytes = sum(size for _, size, _, _, _, _, _, _ in candidates)
    reclaimed = 0
    evicted: list[str] = []
    for mtime, size, label, entry, allowed, allowed_identities, entry_protected, raw_keys in candidates:
        expired = ttl_seconds is not None and (now_ts - mtime) >= float(ttl_seconds)
        over_budget = budget_bytes is not None and total_bytes > int(budget_bytes)
        if not expired and not over_budget:
            continue
        freed = _evict_heavy_bundle_files(
            entry,
            entry_protected,
            allowed_rels=allowed,
            allowed_identities=allowed_identities,
            bundle_root=root,
            excluded_dirs=active_paths,
        )
        if freed > 0:
            reclaimed += freed
            total_bytes = max(0, total_bytes - freed)
            evicted.append(label)
            evicted_keys.update(raw_keys)
            evicted_keys.add(label)
    _pop_ledger_keys(stale_keys | evicted_keys)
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
    explicit_repos = set(failed_repos)
    protected, scan_errors = scan_symlink_targets(protected_roots)

    ledger = _read_failure_ledger(root, FAILED_CHECKPOINTS_LEDGER)
    stale_keys: set[str] = set()
    evicted_keys: set[str] = set()
    candidates: list[tuple[float, int, str, Path]] = []
    protected_skipped: list[str] = []
    for repo in sorted(explicit_repos | set(ledger.keys())):
        if not _REPO_ID.match(repo) or ".." in repo:
            continue
        if repo in active:
            protected_skipped.append(repo)
            continue
        folder = "models--" + repo.replace("/", "--")
        directory = hub_cache / folder
        if directory.is_symlink() or not directory.is_dir():
            if repo in ledger:
                stale_keys.add(repo)
            continue
        try:
            if not directory.resolve().is_relative_to(root):
                continue
        except (OSError, RuntimeError):
            continue
        entry_meta = ledger.get(repo) or {}
        entry_fp = entry_meta.get("artifact_fingerprint")
        fp_matches = True
        if isinstance(entry_fp, Mapping):
            fp_matches = _checkpoint_artifact_fingerprint(directory) == {
                "files": dict(entry_fp.get("files") or {}),
                "links": dict(entry_fp.get("links") or {}),
                "dirs": list(entry_fp.get("dirs") or []),
            }
            if not fp_matches and repo not in explicit_repos:
                # Fresh snapshot/revision was downloaded into this repo since the recorded failure.
                stale_keys.add(repo)
                continue
        if scan_errors or _is_protected(directory, protected):
            protected_skipped.append(repo)
            continue
        size, mtime = _dir_size_and_mtime(directory)
        recorded_ts = entry_meta.get("failed_at") if fp_matches else None
        effective_ts = float(recorded_ts) if isinstance(recorded_ts, (int, float)) else mtime
        candidates.append((effective_ts, size, repo, directory))

    def _pop_ledger_keys(keys: set[str]) -> None:
        if not keys:
            return
        def _apply(entries: dict[str, dict[str, Any]]) -> bool:
            changed = False
            for k in keys:
                if k in entries:
                    entries.pop(k, None)
                    changed = True
            return changed
        _mutate_ledger(root, FAILED_CHECKPOINTS_LEDGER, _apply)

    if scan_errors:
        _pop_ledger_keys(stale_keys)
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
                evicted_keys.add(repo)
        elif receipt.get("status") == "protected":
            protected_skipped.append(repo)
    _pop_ledger_keys(stale_keys | evicted_keys)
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
