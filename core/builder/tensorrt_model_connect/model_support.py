# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve one model to one family through family-owned support declarations."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable


_ID = re.compile(r"[a-z][a-z0-9_]*\Z")
_TRUE = frozenset({"1", "ON", "YES", "TRUE"})


@dataclass(frozen=True)
class ModelMetadata:
    """Raw Hugging Face metadata used only for family discovery."""

    config: dict[str, Any]
    model_index: dict[str, Any]
    files: tuple[str, ...] = ()

    @property
    def model_type(self) -> str:
        value = self.config.get("model_type", "")
        return value if isinstance(value, str) else ""

    @property
    def architectures(self) -> tuple[str, ...]:
        value = self.config.get("architectures", ())
        if isinstance(value, str):
            result = (value,)
        elif isinstance(value, list):
            result = tuple(item for item in value if isinstance(item, str))
        else:
            result = ()
        singular = self.config.get("architecture")
        if isinstance(singular, str) and singular not in result:
            return (*result, singular)
        return result

    @property
    def pipeline_class(self) -> str:
        value = self.model_index.get("_class_name", "")
        return value if isinstance(value, str) else ""


@dataclass(frozen=True)
class Variant:
    """One precision and quantization combination that a family builds.

    ``supported`` variants are expected to have a manifest testcase and a
    hardware test; ``experimental`` variants may be built without that coverage.
    ``manifests`` names the manifests that cover the variant when matching by
    precision and quantization is not exact, for example a profile-restricted variant.
    """

    precision: str
    quantization: str | None = None
    status: str = "supported"
    manifests: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if _ID.fullmatch(self.precision) is None:
            raise ValueError("variant precision must be a lowercase identifier")
        if self.quantization is not None and _ID.fullmatch(self.quantization) is None:
            raise ValueError("variant quantization must be a lowercase identifier or None")
        if self.quantization == "none":
            raise ValueError("an unquantized variant uses quantization=None")
        if self.status not in {"supported", "experimental"}:
            raise ValueError("variant status must be supported or experimental")
        if any(not name for name in self.manifests) or len(set(self.manifests)) != len(
            self.manifests
        ):
            raise ValueError("variant manifests must be non-empty and unique")


@dataclass(frozen=True)
class FamilySupport:
    """Task capabilities returned by one matching family."""

    tasks: tuple[str, ...]
    default_task: str
    default_precision: str = "fp32"
    variants: tuple[Variant, ...] = ()

    def __post_init__(self) -> None:
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("family support tasks must be non-empty and unique")
        if any(_ID.fullmatch(task) is None for task in self.tasks):
            raise ValueError("family support tasks must be lowercase identifiers")
        if self.default_task not in self.tasks:
            raise ValueError("default_task must be one of the supported tasks")
        if self.default_precision not in {"fp16", "bf16", "fp32"}:
            raise ValueError("default_precision must be fp16, bf16, or fp32")
        keys = [(variant.precision, variant.quantization) for variant in self.variants]
        if len(set(keys)) != len(keys):
            raise ValueError("family support variants must be unique by precision and quantization")


DescribeSupport = Callable[[ModelMetadata], FamilySupport | None]


class FamilyResolutionError(ValueError):
    """A model family cannot be selected safely."""


class AmbiguousFamilyError(FamilyResolutionError):
    """More than one family declares support for the same model metadata."""

    def __init__(self, matches: tuple[tuple[str, FamilySupport], ...]) -> None:
        self.matches = matches
        names = ", ".join(family for family, _ in matches)
        super().__init__(f"[support_resolution] multiple families support this model: {names}")


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def family_support(
    *,
    model_types: tuple[str, ...] = (),
    architectures: tuple[str, ...] = (),
    pipeline_classes: tuple[str, ...] = (),
    required_files: tuple[str, ...] = (),
    tasks: tuple[str, ...],
    default_task: str,
    default_precision: str = "fp32",
    variants: tuple[Variant, ...] = (),
) -> DescribeSupport:
    """Create one exact, family-owned support function.

    ``variants`` declares the precision and quantization combinations the family
    builds. ``python -m tools.variant_coverage`` compares the declaration with the
    family code, manifests and hardware tests.
    """

    model_type_keys = frozenset(key for value in model_types if (key := _key(value)))
    architecture_keys = frozenset(key for value in architectures if (key := _key(value)))
    pipeline_keys = frozenset(key for value in pipeline_classes if (key := _key(value)))
    file_keys = frozenset(value for value in required_files if value)
    if not model_type_keys and not architecture_keys and not pipeline_keys and not file_keys:
        raise ValueError("family support must declare at least one model identity")
    support = FamilySupport(
        tasks=tasks,
        default_task=default_task,
        default_precision=default_precision,
        variants=variants,
    )

    def describe(metadata: ModelMetadata) -> FamilySupport | None:
        if _key(metadata.model_type) in model_type_keys:
            return support
        if architecture_keys.intersection(_key(value) for value in metadata.architectures):
            return support
        if _key(metadata.pipeline_class) in pipeline_keys:
            return support
        if file_keys and file_keys.issubset(metadata.files):
            return support
        return None

    return describe


def _read_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read model metadata {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"model metadata must be a JSON object: {path}")
    return value


def load_model_metadata(model_dir: str | Path) -> ModelMetadata:
    """Read the standard Hugging Face identity files from a local snapshot."""

    root = Path(model_dir)
    config = _read_object(root / "config.json")
    index_path = root / "model_index.json"
    if not index_path.exists():
        index_path = root / "modular_model_index.json"
    model_index = _read_object(index_path)
    files = tuple(
        sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())
    )
    if not files:
        raise ValueError(f"model snapshot is empty: {root}")
    return ModelMetadata(config=config, model_index=model_index, files=files)


def resolve_local_model(model: str | Path) -> Path:
    """Resolve an existing local model directory without consulting Hugging Face Hub."""
    local = Path(model)
    if local.is_dir():
        return Path(os.path.abspath(local))
    if local.exists():
        raise ValueError(f"model path is not a directory: {local}")
    raise ValueError(f"local model directory does not exist: {local}")


def resolve_model(model: str, revision: str | None = None) -> Path:
    """Resolve a local directory or download one explicit checkpoint revision."""
    local = Path(model)
    if local.is_dir():
        return local
    if local.exists():
        raise ValueError(f"model path is not a directory: {local}")
    from huggingface_hub import snapshot_download

    # Offline, read the cache only: since huggingface_hub 1.33 a commit-hash revision skips the cache
    # lookup and lists the Hub tree unless the call itself is local-only, which offline mode refuses.
    local_only = {"local_files_only": True} if _hub_offline() else {}
    return Path(
        snapshot_download(
            repo_id=model,
            revision=revision,
            ignore_patterns=["*flax_model*", "*tf_model*"],
            **local_only,
        )
    )


def _hub_offline() -> bool:
    """Whether Hugging Face Hub's offline switch is on, read as huggingface_hub reads it."""
    value = os.environ.get("HF_HUB_OFFLINE") or os.environ.get("TRANSFORMERS_OFFLINE") or ""
    return value.upper() in _TRUE


def _family_directories() -> list[Path]:
    package = importlib.import_module("families")
    root = Path(next(iter(package.__path__)))
    return sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith("_") and _ID.fullmatch(path.name)
    )


def _exec_module_from_path(module_name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _invoke_describe(
    module: ModuleType, label: str, metadata: ModelMetadata
) -> FamilySupport | None:
    describe = getattr(module, "describe", None)
    if not callable(describe):
        raise RuntimeError(f"{label} does not define support.describe()")
    support = describe(metadata)
    if support is not None and not isinstance(support, FamilySupport):
        raise TypeError(f"{label} support.describe() returned an invalid value")
    return support


def _describe_family(family: Path, metadata: ModelMetadata) -> FamilySupport | None:
    module = importlib.import_module(f"families.{family.name}.support")
    return _invoke_describe(module, f"family {family.name!r}", metadata)


def resolve_family(
    metadata: ModelMetadata, requested_family: str | None = None
) -> tuple[str, FamilySupport]:
    """Select one compatible family automatically or by an explicit family ID."""

    directories = _family_directories()
    if requested_family is not None:
        if _ID.fullmatch(requested_family) is None:
            raise FamilyResolutionError(
                "[support_resolution] family must be a lowercase identifier containing only letters, digits, "
                "and underscores"
            )
        selected = next(
            (family for family in directories if family.name == requested_family), None
        )
        if selected is None:
            raise FamilyResolutionError(
                f"[support_resolution] unknown family {requested_family!r}; omit --family to discover compatible families"
            )
        support = _describe_family(selected, metadata)
        if support is None:
            raise FamilyResolutionError(
                f"[support_resolution] family {requested_family!r} does not support this model; "
                "omit --family to discover compatible families"
            )
        return requested_family, support

    matches: list[tuple[str, FamilySupport]] = []
    for family in directories:
        support = _describe_family(family, metadata)
        if support is not None:
            matches.append((family.name, support))

    if not matches:
        identity = metadata.model_type or metadata.pipeline_class or "unknown"
        raise FamilyResolutionError(f"[support_resolution] no family supports model {identity!r}")
    if len(matches) > 1:
        raise AmbiguousFamilyError(tuple(matches))
    return matches[0]


@dataclass(frozen=True)
class _ResolvedExternalFamily:
    family_id: str
    family_dir: Path
    support: FamilySupport
    support_module: ModuleType


def validate_external_family_dir(
    family_dir: str | Path, model_dir: str | Path
) -> tuple[str, Path]:
    """Validate an explicit external family directory before importing any external code."""

    candidate = Path(family_dir)
    if not candidate.exists():
        raise ValueError(f"external family directory does not exist: {candidate}")
    if not candidate.is_dir():
        raise ValueError(f"external family path is not a directory: {candidate}")
    resolved_family = candidate.resolve()
    family_id = resolved_family.name
    if _ID.fullmatch(family_id) is None:
        raise ValueError(
            f"external family directory name {family_id!r} must be a lowercase identifier "
            "matching [a-z][a-z0-9_]*"
        )
    resolved_model = Path(model_dir).resolve()
    if resolved_family.is_relative_to(resolved_model) or resolved_model.is_relative_to(
        resolved_family
    ):
        raise ValueError(
            f"external family directory {resolved_family} must not overlap "
            f"model directory {resolved_model}"
        )
    for required in ("support.py", "model.py"):
        required_path = resolved_family / required
        if not required_path.is_file():
            raise ValueError(
                f"external family directory {resolved_family} is missing required file {required}"
            )
        with required_path.open("rb"):
            pass
    builtin_ids = {path.name for path in _family_directories()}
    if family_id in builtin_ids:
        raise FamilyResolutionError(
            f"external family {family_id!r} conflicts with a built-in family"
        )
    return family_id, resolved_family


def _describe_external_family(
    family_id: str, family_dir: Path, metadata: ModelMetadata
) -> tuple[FamilySupport | None, ModuleType]:
    module_name = f"_trtmc_ext_support_{family_id}_{uuid.uuid4().hex}"
    try:
        module = _exec_module_from_path(module_name, family_dir / "support.py")
        return _invoke_describe(module, f"external family {family_id!r}", metadata), module
    finally:
        sys.modules.pop(module_name, None)


def resolve_external_family_request(
    family_dir: str | Path, model: str | Path
) -> tuple[Path, _ResolvedExternalFamily]:
    """Run canonical external-family preflight: local model -> dir validation -> metadata -> support."""

    try:
        model_dir = resolve_local_model(model)
        family_id, resolved_family = validate_external_family_dir(family_dir, model_dir)
        metadata = load_model_metadata(model_dir)
    except OSError as error:
        raise ValueError(str(error)) from error
    support, support_module = _describe_external_family(family_id, resolved_family, metadata)
    if support is None:
        raise ValueError(f"external family {family_id!r} does not support model at {model_dir}")
    return model_dir, _ResolvedExternalFamily(
        family_id=family_id,
        family_dir=resolved_family,
        support=support,
        support_module=support_module,
    )
