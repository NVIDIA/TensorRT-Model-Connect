# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build missing benchmark bundles through the public build command."""

from __future__ import annotations

import os
import hashlib
import http.client
import importlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from tensorrt_model_connect.build_cli import _resolve_model
from tensorrt_model_connect import BuildRequest, family_cli, provenance as core_provenance
import tensorrt_model_connect

from .catalog import family_build_spec
from .types import BenchmarkError, ModelDescriptor, ResolvedCase


@dataclass(frozen=True)
class BundlePreparation:
    model: str
    status: str
    bundle: Path
    model_dir: Path | None = None
    build_time_s: float | None = None
    command: tuple[str, ...] = ()
    stdout_log: Path | None = None
    stderr_log: Path | None = None
    build_identity: str | None = None
    # Core build provenance reported by `trtmc inspect`; None when not inspected
    # or when the bundle records none.
    provenance: Mapping[str, Any] | None = None
    compatible_primary: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "status": self.status,
            "bundle": str(self.bundle),
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "build_time_s": self.build_time_s,
            "command": list(self.command),
            "stdout_log": str(self.stdout_log) if self.stdout_log else None,
            "stderr_log": str(self.stderr_log) if self.stderr_log else None,
            "build_identity": self.build_identity,
            "provenance": self.provenance,
            **({"bundle_primary_task": self.compatible_primary} if self.compatible_primary else {}),
            "included_in_performance_metrics": False,
        }


@dataclass(frozen=True)
class _BuildPlan:
    model: ModelDescriptor
    model_dir: Path
    bundle: Path
    command: tuple[str, ...]
    timeout_s: int
    identity: str | None
    runtime_root: Path | None
    cases: tuple[ResolvedCase, ...]
    # The pinned checkpoint the bundle must record; None for an explicit model directory.
    checkpoint: Mapping[str, str] | None


class BundleBuilder:
    """A managed bundle cache with a benchmark-owned build identity receipt."""

    def __init__(
        self,
        cache_root: Path | None = None,
        *,
        model_dirs: Mapping[str, Path] | None = None,
    ) -> None:
        self.cache_root = (cache_root or default_bundle_cache()).expanduser().resolve()
        self.model_dirs = {
            name: path.expanduser().resolve() for name, path in (model_dirs or {}).items()
        }

    def provisional_path(self, model: ModelDescriptor) -> Path:
        return self.cache_root / model.name / model.bundle_name

    def prepare(
        self,
        cases: Iterable[ResolvedCase],
        *,
        allow_build: bool,
        rebuild: bool,
        dry_run: bool,
    ) -> tuple[tuple[ResolvedCase, ...], tuple[BundlePreparation, ...]]:
        resolved = tuple(cases)
        explicit_bundles = {
            case.bundle_path.expanduser().resolve() for case in resolved if case.bundle_is_explicit
        }
        groups: dict[tuple[Path, Path], list[ResolvedCase]] = {}
        for case in resolved:
            key = (case.model.manifest_path, case.bundle_path.expanduser().resolve())
            groups.setdefault(key, []).append(case)

        replacements: dict[tuple[Path, Path], tuple[Path, str | None]] = {}
        records: list[BundlePreparation] = []
        for key, grouped in groups.items():
            path, record = self._prepare_group(
                grouped,
                key[1],
                protected=key[1] in explicit_bundles,
                allow_build=allow_build,
                rebuild=rebuild,
                dry_run=dry_run,
            )
            replacements[key] = (path, record.compatible_primary)
            records.append(record)

        updated = []
        for case in resolved:
            path, primary = replacements[
                (case.model.manifest_path, case.bundle_path.expanduser().resolve())
            ]
            case = case.with_values(bundle_path=path)
            if primary:
                # Keep the worker's physical identity check and select the requested bound Task.
                case = replace(case, bundle_primary_task=primary, selected_task=case.effective_task)
            updated.append(case)
        return tuple(updated), tuple(records)

    def _prepare_group(
        self,
        cases: Sequence[ResolvedCase],
        requested: Path,
        *,
        protected: bool,
        allow_build: bool,
        rebuild: bool,
        dry_run: bool,
    ) -> tuple[Path, BundlePreparation]:
        model = cases[0].model
        managed = _is_relative_to(requested, self.cache_root) and not protected
        if requested.is_file() and not managed and not rebuild:
            provenance, compatible_primary = None, None
            if not dry_run:
                provenance, compatible_primary = _inspect_bundle(
                    requested,
                    model,
                    cases[0].runtime_root,
                    _manifest_checkpoint(model),
                    explicit=all(case.bundle_is_explicit for case in cases),
                    case_task=_shared_case_task(cases),
                )
            return requested, BundlePreparation(
                model.name,
                "would_reuse" if dry_run else "reused",
                requested,
                provenance=provenance,
                compatible_primary=compatible_primary,
            )
        if requested.is_file() and not managed:
            raise BenchmarkError(
                f"--rebuild cannot overwrite explicit bundle {requested}; "
                "omit --bundle to rebuild the managed cache"
            )
        if not managed:
            raise BenchmarkError(f"explicit bundle does not exist: {requested}")
        if not requested.is_file() and not allow_build:
            raise BenchmarkError(f"bundle for {model.name} is unavailable and --no-build was set")

        plan = self._plan(model, cases)
        if not rebuild and _matches_receipt(plan):
            provenance = None
            if not dry_run:
                provenance = _validate_bundle(
                    plan.bundle, model, plan.runtime_root, plan.checkpoint
                )
            return plan.bundle, BundlePreparation(
                model.name,
                "would_reuse" if dry_run else "reused",
                plan.bundle,
                build_identity=plan.identity,
                provenance=provenance,
            )
        if not allow_build:
            raise BenchmarkError(
                f"managed bundle for {model.name} has no matching immutable build identity; "
                "remove --no-build to rebuild, or provide an explicit --bundle"
            )
        if dry_run:
            return plan.bundle, BundlePreparation(
                model.name,
                "would_build",
                plan.bundle,
                model_dir=plan.model_dir,
                command=plan.command,
            )
        return plan.bundle, self._build(plan)

    def _plan(self, model: ModelDescriptor, cases: Sequence[ResolvedCase]) -> _BuildPlan:
        explicit = (
            self.model_dirs.get(model.name)
            or self.model_dirs.get(model.family)
            or self.model_dirs.get("")
        )
        if explicit is not None and not explicit.is_dir():
            raise BenchmarkError(f"model directory does not exist: {explicit}")
        if explicit is None and not model.hf_id:
            raise BenchmarkError(f"{model.name} has no hf_id; pass --model-dir")
        try:
            model_dir = _resolve_model(
                str(explicit) if explicit is not None else model.hf_id,
                None if explicit is not None else model.hf_revision or None,
            ).resolve()
        except Exception as error:
            raise BenchmarkError(
                f"cannot materialize checkpoint {model.hf_id!r} for {model.name}: {error}"
            ) from error
        bundle = self.provisional_path(model)
        command = _build_command(model, model_dir, bundle, cases)
        timeout = int(os.environ.get("TRTMC_BENCH_BUILD_TIMEOUT_S", "3600"))
        if timeout <= 0:
            raise BenchmarkError("TRTMC_BENCH_BUILD_TIMEOUT_S must be positive")
        identity = _build_identity(model, model_dir, command) if explicit is None else None
        checkpoint = _manifest_checkpoint(model) if explicit is None else None
        return _BuildPlan(
            model,
            model_dir,
            bundle,
            command,
            timeout,
            identity,
            cases[0].runtime_root,
            tuple(cases),
            checkpoint,
        )

    def _build(self, plan: _BuildPlan) -> BundlePreparation:
        plan.bundle.parent.mkdir(parents=True, exist_ok=True)
        stdout_log = plan.bundle.parent / "build.stdout.log"
        stderr_log = plan.bundle.parent / "build.stderr.log"
        descriptor, raw_temporary = tempfile.mkstemp(
            prefix=".trtmc-bench-", suffix=".bundle", dir=plan.bundle.parent
        )
        os.close(descriptor)
        temporary = Path(raw_temporary)
        temporary.unlink()
        staged_deps = _stage_hf_dependencies(plan.model.manifest_path)
        build_env = None
        if staged_deps:
            build_env = {**os.environ, _STAGED_DEPENDENCIES_ENV: json.dumps(staged_deps)}
        model_dir = _buildable_model_dir(
            plan.model.family, plan.model_dir, plan.bundle.parent / "checkpoint"
        )
        model_dir = _with_external_files(
            plan.model.manifest_path, model_dir, plan.bundle.parent / "staged"
        )
        command = _build_command(plan.model, model_dir, temporary, plan.cases)
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=plan.timeout_s,
                check=False,
                env=build_env,
            )
        except subprocess.TimeoutExpired as error:
            _write(stdout_log, _text(error.stdout))
            _write(stderr_log, _text(error.stderr) or "build timed out\n")
            temporary.unlink(missing_ok=True)
            raise BenchmarkError(
                f"bundle build for {plan.model.name} timed out; see {stderr_log}",
                stage="build",
                domain="benchmark",
                code="bundle_build_timeout",
                artifacts=(("stdout", stdout_log), ("stderr", stderr_log)),
            ) from error
        elapsed = time.monotonic() - started
        _write(stdout_log, completed.stdout)
        _write(stderr_log, completed.stderr)
        if completed.returncode != 0 or not temporary.is_file():
            temporary.unlink(missing_ok=True)
            raise BenchmarkError(
                f"bundle build for {plan.model.name} failed with exit code "
                f"{completed.returncode}; see {stderr_log}",
                stage="build",
                domain="benchmark",
                code="bundle_build_failed",
                artifacts=(("stdout", stdout_log), ("stderr", stderr_log)),
            )
        try:
            provenance = _validate_bundle(temporary, plan.model, plan.runtime_root, plan.checkpoint)
        except BenchmarkError:
            temporary.unlink(missing_ok=True)
            raise
        os.replace(temporary, plan.bundle)
        _write_receipt(plan)
        return BundlePreparation(
            plan.model.name,
            "built",
            plan.bundle,
            model_dir=plan.model_dir,
            build_time_s=elapsed,
            command=plan.command,
            stdout_log=stdout_log,
            stderr_log=stderr_log,
            build_identity=plan.identity,
            provenance=provenance,
        )


def _validate_alternate_profile(
    model: ModelDescriptor, info: Mapping[str, Any], recorded: Mapping[str, Any]
) -> None:
    # Compare against the same public request defaults and serialization used by the bundle writer.
    defaults = BuildRequest(
        model_dir=model.manifest_path.parent,
        output_path=Path(model.bundle_name),
        family=model.family,
        task=model.task,
        precision=model.precision,
    )
    expected = core_provenance.build_inputs(defaults)
    spec = family_build_spec(model.family) or {}
    family_defaults = {
        arg["name"]: arg["default"] for arg in spec.get("arguments", ()) if "default" in arg
    }
    # The family CLI omits null options, leaving the declared defaults in effect.
    settings = {key: value for key, value in model.build_settings.items() if value is not None}
    backend = settings.pop("backend", family_defaults.get("backend", defaults.backend))
    if info.get("backend") != backend or settings.keys() - expected.keys():
        raise BenchmarkError(
            f"bundle build settings mismatch for {model.name}: cannot verify alternate profile"
        )
    expected.update((key, value) for key, value in family_defaults.items() if key in expected)
    expected.update(settings)
    expected["precision"] = model.precision
    if model.parallelism:
        for name, value in zip(
            ("tensor_parallel_size", "context_parallel_size"), model.parallelism
        ):
            if value is not None:
                expected[name] = value
    build = recorded.get("build")
    if not isinstance(build, Mapping):
        raise BenchmarkError(
            f"bundle build settings mismatch for {model.name}: missing build record"
        )
    actual = dict(build)
    for profile in (expected, actual):
        if profile.get("quantization") == "none":
            profile["quantization"] = None
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise BenchmarkError(
            f"bundle build settings mismatch for {model.name}: alternate primary requires the same profile"
        )


def _inspect_bundle(
    bundle: Path,
    model: ModelDescriptor,
    runtime_root: Path | None,
    checkpoint: Mapping[str, str] | None,
    *,
    explicit: bool = False,
    case_task: str | None = None,
) -> tuple[Mapping[str, Any] | None, str | None]:
    """Return the build provenance and any explicitly accepted alternate primary Task.

    ``case_task``: the Task the testcase selects. A family test that runs another Task of its model
    builds its bundle for that Task (kandinsky6 image-to-audio-video), which is that testcase's bundle."""
    # Reuse the public native Bundle reader; do not duplicate its file parser in Python.
    native = runtime_root / "trtmc" if runtime_root is not None else None
    command = (
        [str(native)]
        if native is not None and native.is_file()
        else [sys.executable, "-m", "tensorrt_model_connect"]
    )
    command.extend(("inspect", str(bundle)))
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BenchmarkError(f"cannot inspect bundle {bundle}: {error}") from error
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise BenchmarkError(f"cannot inspect bundle {bundle}: {detail}")
    try:
        info = json.loads(result.stdout)
        actual = info["family"], info["task"]
        # Inspectors that predate core build provenance omit the field.
        provenance = info.get("provenance")
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise BenchmarkError(f"invalid bundle inspection result for {bundle}") from error
    if provenance is not None and not isinstance(provenance, dict):
        raise BenchmarkError(f"invalid bundle inspection result for {bundle}")
    compatible = explicit and actual[1] in model.compatible_bundle_tasks
    own = case_task is not None and actual[1] == case_task != model.task
    if actual[0] != model.family or (actual[1] != model.task and not compatible and not own):
        raise BenchmarkError(
            f"bundle identity mismatch for {bundle}: expected family {model.family!r} "
            f"and Task {model.task!r}, found family {actual[0]!r} and Task {actual[1]!r}; "
            "rebuild the managed cache with --rebuild, or select a matching explicit bundle"
        )
    recorded = (provenance or {}).get("checkpoint")
    if compatible and (checkpoint is None or recorded is None):
        raise BenchmarkError(
            f"bundle checkpoint identity is required to reuse an alternate Task: {bundle}"
        )
    if checkpoint is not None and recorded is not None and recorded != checkpoint:
        raise BenchmarkError(
            f"bundle checkpoint mismatch for {bundle}: {model.name} pins "
            f"{json.dumps(dict(checkpoint), sort_keys=True)}, but the bundle records "
            f"{json.dumps(recorded, sort_keys=True)}; rebuild the managed cache with "
            "--rebuild, or select a matching explicit bundle"
        )
    if compatible:
        _validate_alternate_profile(model, info, provenance)
    return provenance, actual[1] if compatible or own else None


def _shared_case_task(cases: Sequence[ResolvedCase]) -> str | None:
    tasks = {case.effective_task for case in cases}
    return tasks.pop() if len(tasks) == 1 else None


def _validate_bundle(
    bundle: Path,
    model: ModelDescriptor,
    runtime_root: Path | None,
    checkpoint: Mapping[str, str] | None,
) -> Mapping[str, Any] | None:
    """Fresh and cache-managed bundles must match the manifest primary exactly."""
    provenance, _ = _inspect_bundle(bundle, model, runtime_root, checkpoint)
    return provenance


def _manifest_checkpoint(model: ModelDescriptor) -> dict[str, str] | None:
    if not model.hf_id or not model.hf_revision:
        return None
    return {"hf_id": model.hf_id, "revision": model.hf_revision}


def _builder_files(root: Path) -> list[Path]:
    """Every file a build may read under ``root``: Python sources and the data next to them
    (``cli.json``, FP8 / NVFP4 scale tables, ...). Tests, bytecode and documentation are left out."""
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or "tests" in relative.parts or "__pycache__" in relative.parts:
            continue
        if path.suffix in {".md", ".pyc"}:
            continue
        files.append(path)
    return files


def _source_digest(model: ModelDescriptor) -> str:
    specification = importlib.util.find_spec(f"families.{model.family}")
    if specification is None or not specification.origin:
        raise BenchmarkError(f"cannot identify builder sources for {model.family}")
    roots = (Path(tensorrt_model_connect.__file__).parent, Path(specification.origin).parent)
    digest = hashlib.sha256()
    for index, root in enumerate(roots):
        for path in _builder_files(root):
            digest.update(f"{index}/{path.relative_to(root).as_posix()}\0".encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _build_identity(model: ModelDescriptor, checkpoint: Path, command: Sequence[str]) -> str | None:
    # Hugging Face snapshot directories are immutable revisions. Arbitrary local
    # checkpoints are deliberately rebuilt instead of trusting file timestamps.
    if checkpoint.parent.name != "snapshots" or not re.fullmatch("[0-9a-f]{40}", checkpoint.name):
        return None
    versions = {}
    for package in ("tensorrt", "tensorrt-cu13", "torch", "numpy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    identity = {
        "manifest": hashlib.sha256(model.manifest_path.read_bytes()).hexdigest(),
        "checkpoint_revision": checkpoint.name,
        "command": list(command),
        "source": _source_digest(model),
        "python": sys.version,
        "packages": versions,
        "build_environment": {
            key: value for key, value in os.environ.items() if key.startswith("TRTMC_")
        },
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _receipt_path(bundle: Path) -> Path:
    return bundle.with_suffix(bundle.suffix + ".benchmark.json")


def _matches_receipt(plan: _BuildPlan) -> bool:
    # File identity/change metadata catches replacements and in-place writes,
    # including copies that preserve mtime. This is cache invalidation, not a
    # cryptographic guarantee about the serialized bundle's contents.
    if plan.identity is None or not plan.bundle.is_file():
        return False
    try:
        receipt = json.loads(_receipt_path(plan.bundle).read_text(encoding="utf-8"))
        stat = plan.bundle.stat()
        return receipt == {
            "schema_version": "trtmc.benchmark-build/v1",
            "identity": plan.identity,
            "bundle_size": stat.st_size,
            "bundle_mtime_ns": stat.st_mtime_ns,
            "bundle_ctime_ns": stat.st_ctime_ns,
            "bundle_device": stat.st_dev,
            "bundle_inode": stat.st_ino,
        }
    except (OSError, ValueError):
        return False


def _write_receipt(plan: _BuildPlan) -> None:
    path = _receipt_path(plan.bundle)
    if plan.identity is None:
        path.unlink(missing_ok=True)
        return
    stat = plan.bundle.stat()
    receipt = {
        "schema_version": "trtmc.benchmark-build/v1",
        "identity": plan.identity,
        "bundle_size": stat.st_size,
        "bundle_mtime_ns": stat.st_mtime_ns,
        "bundle_ctime_ns": stat.st_ctime_ns,
        "bundle_device": stat.st_dev,
        "bundle_inode": stat.st_ino,
    }
    # The receipt contains only digests and bundle metadata, not source paths or
    # environment values. It is published after the successfully built bundle.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(receipt, stream, sort_keys=True)
    os.replace(stream.name, path)


def default_bundle_cache() -> Path:
    configured = os.environ.get("TRTMC_BENCH_CACHE_DIR")
    if configured:
        return Path(configured)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "trtmc/bench/bundles"


def _buildable_model_dir(family: str, model_dir: Path, destination: Path) -> Path:
    """The checkpoint directory the family builder reads.

    A family whose builder needs a converted checkpoint (an older official
    ``pytorch_model.bin`` the builder does not read) states it with
    ``families/<family>/convert_checkpoint.py:prepare``; the converted copy
    lives next to the bundle, and the build identity stays the pinned source.
    """
    name = f"families.{family}.convert_checkpoint"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name not in {"families", f"families.{family}", name}:
            raise
        return model_dir
    prepare = getattr(module, "prepare", None)
    if prepare is None:
        return model_dir
    try:
        return Path(prepare(model_dir, destination))
    except Exception as error:
        raise BenchmarkError(
            f"cannot prepare the {family} checkpoint {model_dir}: {error}"
        ) from error


def _mirror_checkpoint_tree(
    source: Path,
    destination: Path,
    *,
    _ancestors: frozenset[tuple[int, int]] | None = None,
    _dest_key: tuple[int, int] | None = None,
) -> None:
    """Mirror ``source`` into ``destination`` with real directories and file symlinks so ``Path.rglob`` sees nested files."""
    src_stat = source.stat()
    src_key = (src_stat.st_dev, src_stat.st_ino)
    ancestors = frozenset({src_key}) if _ancestors is None else (_ancestors | {src_key})
    destination.mkdir(parents=True, exist_ok=True)
    if _dest_key is None:
        dst_stat = destination.stat()
        _dest_key = (dst_stat.st_dev, dst_stat.st_ino)
    for entry in source.iterdir():
        target = destination / entry.name
        if entry.is_symlink():
            if entry.is_dir():
                raise BenchmarkError(
                    f"refusing to traverse directory symlink in checkpoint: {entry}"
                )
            if not target.exists() and not target.is_symlink():
                target.symlink_to(entry.resolve())
        elif entry.is_dir():
            info = entry.stat()
            entry_key = (info.st_dev, info.st_ino)
            if entry_key in ancestors or entry_key == _dest_key:
                continue
            if target.is_symlink():
                target.unlink()
            _mirror_checkpoint_tree(entry, target, _ancestors=ancestors, _dest_key=_dest_key)
        elif not target.exists() and not target.is_symlink():
            target.symlink_to(entry.resolve())


def _with_external_files(manifest_path: Path, model_dir: Path, destination: Path) -> Path:
    """The checkpoint with the files its manifest stages beside it (``external_files``: ``path`` and ``url``,
    for example a gated tokenizer's identical public copy), as catalog CI stages them. Without a missing file
    the checkpoint is used as is; otherwise ``destination`` links every checkpoint entry and holds the
    downloaded files, kept for the next build."""
    import urllib.request

    try:
        files = (
            json.loads(Path(manifest_path).read_text(encoding="utf-8")).get("external_files") or []
        )
    except (OSError, ValueError) as error:
        raise BenchmarkError(f"cannot read {manifest_path}: {error}") from error
    missing = []
    for item in files:
        relative = Path(str(item.get("path") or ""))
        if (
            not item.get("url")
            or not relative.parts
            or relative.is_absolute()
            or ".." in relative.parts
        ):
            raise BenchmarkError(
                f"{manifest_path}: external file {item!r} needs a relative path and a url"
            )
        if not (model_dir / relative).exists():
            missing.append((relative, str(item["url"])))
    if not missing:
        return model_dir
    _mirror_checkpoint_tree(model_dir, destination)
    for relative, url in missing:
        target = destination / relative
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "trtmc-benchmark/1.0"})
            with (
                urllib.request.urlopen(request, timeout=600) as response,
                open(partial, "wb") as handle,
            ):
                content_length_hdr = (
                    response.headers.get("Content-Length")
                    if getattr(response, "headers", None)
                    else None
                )
                expected_length: int | None = None
                if isinstance(content_length_hdr, str) and content_length_hdr.strip().isdigit():
                    expected_length = int(content_length_hdr.strip())
                written = 0
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    handle.write(chunk)
                    written += len(chunk)
                remaining = getattr(response, "length", None)
                if expected_length is not None and written != expected_length:
                    raise http.client.IncompleteRead(b"", expected_length - written)
                if isinstance(remaining, int) and remaining > 0:
                    raise http.client.IncompleteRead(b"", remaining)
        except (OSError, http.client.HTTPException) as error:
            partial.unlink(missing_ok=True)
            raise BenchmarkError(
                f"[asset_fetch] cannot download external file {relative} from {url}: {error}"
            ) from error
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        partial.rename(target)
    return destination


_STAGED_DEPENDENCIES_ENV = "TRTMC_GPU_STAGED_DEPENDENCIES"


def _stage_hf_dependencies(manifest_path: Path) -> list[dict[str, Any]]:
    """Download every auxiliary repository declared in ``manifest["hf_dependencies"]`` into the
    Hugging Face cache and return ``TRTMC_GPU_STAGED_DEPENDENCIES`` records for the build subprocess.

    Pre-existing records in ``TRTMC_GPU_STAGED_DEPENDENCIES`` are preserved and reused. When
    ``HF_HUB_OFFLINE`` is enabled, an uncached optional dependency is skipped so offline builds that
    already have their required assets are not blocked by E2E-only reference repositories.
    """
    try:
        deps = (
            json.loads(Path(manifest_path).read_text(encoding="utf-8")).get("hf_dependencies") or []
        )
    except (OSError, ValueError) as error:
        raise BenchmarkError(
            f"cannot read {manifest_path}: {error}",
            stage="build",
            domain="benchmark",
            code="invalid_manifest",
        ) from error
    if not isinstance(deps, list):
        raise BenchmarkError(
            f"{manifest_path}: hf_dependencies must be a list",
            stage="build",
            domain="benchmark",
            code="invalid_manifest",
        )
    if not deps:
        return []
    existing_raw = os.environ.get(_STAGED_DEPENDENCIES_ENV)
    staged: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()
    if existing_raw:
        try:
            existing = json.loads(existing_raw)
        except ValueError:
            existing = []
        if isinstance(existing, list):
            for entry in existing:
                if (
                    isinstance(entry, Mapping)
                    and isinstance(entry.get("repo_id"), str)
                    and isinstance(entry.get("path"), str)
                    and Path(entry["path"]).is_dir()
                ):
                    key = (entry["repo_id"], entry.get("requested_revision"))
                    if key not in seen:
                        seen.add(key)
                        staged.append(dict(entry))
    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    for item in deps:
        if (
            not isinstance(item, Mapping)
            or not isinstance(item.get("repo_id"), str)
            or not item["repo_id"].strip()
        ):
            raise BenchmarkError(
                f"{manifest_path}: hf_dependency {item!r} requires a non-empty repo_id",
                stage="build",
                domain="benchmark",
                code="invalid_manifest",
            )
        repo_id = item["repo_id"].strip()
        raw_rev = item.get("revision")
        if raw_rev is not None and (not isinstance(raw_rev, str) or not raw_rev.strip()):
            raise BenchmarkError(
                f"{manifest_path}: hf_dependency {repo_id!r} has invalid revision {raw_rev!r}",
                stage="build",
                domain="benchmark",
                code="invalid_manifest",
            )
        requested_rev = raw_rev.strip() if isinstance(raw_rev, str) else None
        key = (repo_id, requested_rev)
        if key in seen:
            continue
        seen.add(key)
        try:
            snapshot = Path(_resolve_model(repo_id, requested_rev)).resolve()
        except Exception as error:
            if offline:
                continue
            raise BenchmarkError(
                f"[asset_fetch] cannot download hf_dependency {repo_id}"
                + (f"@{requested_rev}" if requested_rev else "")
                + f": {error}",
                stage="build",
                domain="benchmark",
                code="asset_fetch_failed",
            ) from error
        resolved_rev = snapshot.name
        if len(resolved_rev) != 40 or any(ch not in "0123456789abcdef" for ch in resolved_rev):
            resolved_rev = (
                requested_rev if (requested_rev and len(requested_rev) == 40) else resolved_rev
            )
        staged.append(
            {
                "repo_id": repo_id,
                "requested_revision": requested_rev,
                "resolved_revision": resolved_rev,
                "path": str(snapshot),
            }
        )
    return staged


def _build_command(
    model: ModelDescriptor,
    model_dir: Path,
    bundle: Path,
    cases: Sequence[ResolvedCase],
) -> tuple[str, ...]:
    spec = family_build_spec(model.family)
    if spec is not None:
        names = {argument["name"] for argument in spec["arguments"]}
        values = dict(model.build_settings)
        for name, value in (
            ("model", str(model_dir)),
            ("output", str(bundle)),
            ("task", model.task),
            ("precision", model.precision),
        ):
            if name in names:
                values[name] = value
        if not {"model", "output"} <= names:
            raise BenchmarkError(
                f"{model.family} build command requires model and output arguments"
            )
        try:
            arguments = family_cli.serialize_arguments(spec, values)
        except (TypeError, ValueError) as error:
            raise BenchmarkError(f"invalid {model.family} build arguments: {error}") from error
        return (sys.executable, "-m", "tensorrt_model_connect", model.family, "build", *arguments)
    settings = model.build_settings
    command = [
        sys.executable,
        "-m",
        "tensorrt_model_connect",
        "build",
        str(model_dir),
        "-o",
        str(bundle),
        "--task",
        model.task,
        "--precision",
        model.precision,
    ]
    flags = (
        ("max_sequence_length", "--max-sequence-length"),
        ("image_height", "--image-height"),
        ("image_width", "--image-width"),
        ("video_num_frames", "--video-num-frames"),
        ("max_batch_size", "--max-batch-size"),
        ("tensor_parallel_size", "--tensor-parallel-size"),
        ("context_parallel_size", "--context-parallel-size"),
        ("quantization", "--quantization"),
        ("backend", "--backend"),
    )
    for name, flag in flags:
        value = settings.get(name)
        if value is not None:
            command.extend((flag, str(value)))
    for layer in settings.get("fp32_layers", ()):
        command.extend(("--fp32-layer", str(int(layer))))
    if settings.get("dynamic_kv_cache", False):
        command.append("--dynamic-kv-cache")

    image_cases = [case for case in cases if case.operation == "generate_image"]
    if image_cases:
        heights = [int(case.request.get("height", 0)) for case in image_cases]
        widths = [int(case.request.get("width", 0)) for case in image_cases]
        batches = [int(case.request.get("batch_size", 1)) for case in image_cases]
        _replace_value(command, "--image-height", max(heights, default=0))
        _replace_value(command, "--image-width", max(widths, default=0))
        _replace_value(command, "--max-batch-size", max(batches, default=1))
    return tuple(command)


def _replace_value(command: list[str], flag: str, value: int) -> None:
    if value <= 0:
        return
    if flag in command:
        command[command.index(flag) + 1] = str(value)
    else:
        command.extend((flag, str(value)))


def _write(path: Path, value: str) -> None:
    path.write_text(value, encoding="utf-8")


def _text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True
