# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qualification configuration of a catalog model, derived rather than written.

A model's configuration is its catalog entry (checkpoint, revision, precision, bundle, Task) combined
with the defaults of its Task (config/tasks.yaml). The candidate is the catalog bundle as shipped;
accuracy comes from the Task's gold-labelled benchmarks (``absolute``) and whole-output checks
(``supplementary``); a model with neither declares ``accuracy_source: none`` (Perf only). The native
reference is the generic Hugging Face adapter of the operation, or the family's own (``reference.adapter``).
A profile's settings live in config/models/<profile>.yaml. Output checks may reference the owning family's static contracts.
Whether a profile runs is not part of its configuration (``selection``). A quantized profile is qualified as its
model's highest-precision
configuration (``qualified_as``): the same benchmarks, requests and native reference, its own candidate.
A precision variant without a configuration of its own takes its highest-precision sibling's the same way.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import yaml

from .config import CONFIG_ROOT, ConfigError, Environment, load_suite, load_tasks, load_yaml_cached
from .compat import configuration

_JSON_CACHE: dict[str, tuple[bytes, Any]] = {}
_JSON_CACHE_MAX = 4096
_MANIFEST_CATALOG_CACHE: dict[tuple[Path, Path], tuple[Any, tuple[Any, ...]]] = {}
_MANIFEST_CATALOG_CACHE_MAX = 16
# Guard window (ns) for coarse kernel filesystem timestamps (~1-4 ms on Linux): files modified
# within this window also hash their contents so rapid same-length overwrites never hit stale cache.
_RACY_STAT_WINDOW_NS = 100_000_000


def _load_generic_adapter_registry() -> tuple[set[str], set[str]]:
    """Consume the single authoritative generic reference registry from ``trtmc_perf_serving``.

    Prefer the checkout's own ``registry.py`` directly (without importing the parent serving
    package or PyTorch) so an older installed ``trtmc_perf_serving`` on ``sys.path`` cannot
    shadow it or pull in optional runtime dependencies.
    """
    registry_file = (
        Path(__file__).resolve().parents[2]
        / "perf_serving"
        / "trtmc_perf_serving"
        / "backends"
        / "reference"
        / "registry.py"
    )
    if registry_file.is_file():
        spec = importlib.util.spec_from_file_location(
            "_trtmc_checkout_reference_registry", registry_file
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"failed to load generic reference registry from {registry_file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return set(module.supported_operations()), set(module.NO_GENERIC_TASKS)
    from trtmc_perf_serving.backends.reference.registry import NO_GENERIC_TASKS as _SERVE_NO_GENERIC
    from trtmc_perf_serving.backends.reference.registry import supported_operations

    return set(supported_operations()), set(_SERVE_NO_GENERIC)


# Operations and task exclusions consumed from trtmc_perf_serving.backends.reference.
HF_OPERATIONS, NO_GENERIC_TASKS = _load_generic_adapter_registry()
PRECISIONS = ("fp16", "bf16", "fp32")
# A configuration's numeric precision (its quantization, else its precision): a quantized checkpoint ranks below
# every unquantized one, and bf16, the usual checkpoint dtype, above fp16.
PRECISION_RANK = {
    "int4": 1,
    "int4_awq": 1,
    "nvfp4": 1,
    "int8": 2,
    "fp8": 2,
    "fp16": 3,
    "bf16": 4,
    "fp32": 5,
}
# Profile-name parts that only name a precision or quantization (``nemotron-nano-4b-int4-awq``).
PRECISION_NAME_PARTS = set(PRECISION_RANK) | {"awq"}
# Checkpoints above this size (bytes) measure fewer requests per run: native references of large models
# take seconds per request, and three runs still give the confidence interval.
LARGE_CHECKPOINT_BYTES = 16 * 2**30
LARGE_MODEL_MEASUREMENT = {"settle_s": 0, "warmup": 1, "requests": 3, "runs": 5}
# An entry's input preparation, also used by Perf when it takes requests from this suite.
SUITE_INPUT_OPTIONS = ("min_image_side", "letterbox", "prompt_prefix", "prompt_suffix")


def checkpoint_bytes(hf_id: str, revision: str | None) -> int | None:
    """Total tensor size from the cached safetensors index (None when unknown)."""
    try:
        from huggingface_hub import try_to_load_from_cache

        index = try_to_load_from_cache(hf_id, "model.safetensors.index.json", revision=revision)
        if isinstance(index, str):
            return (
                int(json.loads(Path(index).read_text()).get("metadata", {}).get("total_size", 0))
                or None
            )
    except Exception:  # noqa: BLE001 - size is only a measurement hint
        return None
    return None


def deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _import_repository(repository: Path) -> None:
    for root in (repository, repository / "core/builder", repository / "apps/benchmark"):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))


def smoke_variant(name: str, hf_id: str) -> bool:
    """An L0 smoke or regression variant: the marker is in the profile's own suffix, not in its checkpoint's
    name (``patchtst-etth1-regression-distribution`` is a regression model, not a regression variant)."""
    checkpoint = hf_id.rsplit("/", 1)[-1].lower()
    suffix = name.lower().replace(checkpoint, "", 1) if checkpoint else name.lower()
    return "-l0-" in f"-{suffix}-" or "-regression-" in f"-{suffix}-"


def _load_json_cached(path: Path) -> Any:
    raw = path.read_bytes()
    key = os.fspath(path)
    cached = _JSON_CACHE.get(key)
    if cached is not None and cached[0] == raw:
        return cached[1]
    value = json.loads(raw.decode("utf-8"))
    if len(_JSON_CACHE) >= _JSON_CACHE_MAX and key not in _JSON_CACHE:
        _JSON_CACHE.clear()
    _JSON_CACHE[key] = (raw, value)
    return value


def _file_fingerprint(path: str | Path, st: os.stat_result, cutoff_ns: int) -> tuple[Any, ...]:
    base: tuple[Any, ...] = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    if max(st.st_mtime_ns, st.st_ctime_ns) < cutoff_ns:
        return base
    try:
        digest = hashlib.blake2b(Path(path).read_bytes(), digest_size=16).digest()
    except OSError:
        digest = None
    return (*base, digest)


def _manifest_catalog_signature(families_root: Path, cli_root: Path) -> tuple[Any, ...]:
    cutoff_ns = time.time_ns() - _RACY_STAT_WINDOW_NS
    records: list[tuple[str, tuple[Any, ...] | None, tuple[tuple[str, tuple[Any, ...] | None], ...]]] = []
    with os.scandir(families_root) as family_it:
        for fam in family_it:
            try:
                is_dir = fam.is_dir(follow_symlinks=True)
            except OSError:
                is_dir = False
            if not is_dir:
                continue
            cli_path = cli_root / fam.name / "cli.json"
            try:
                cst = cli_path.stat()
                cli_sig: tuple[Any, ...] | None = _file_fingerprint(cli_path, cst, cutoff_ns)
            except OSError:
                cli_sig = None
            manifests_dir = os.path.join(fam.path, "tests", "manifests")
            manifests: list[tuple[str, tuple[Any, ...] | None]] = []
            try:
                with os.scandir(manifests_dir) as manifest_it:
                    for entry in manifest_it:
                        if not entry.name.endswith(".json"):
                            continue
                        try:
                            fst = entry.stat(follow_symlinks=True)
                            manifests.append((entry.name, _file_fingerprint(entry.path, fst, cutoff_ns)))
                        except OSError:
                            manifests.append((entry.name, None))
            except OSError:
                pass
            manifests.sort()
            records.append((fam.name, cli_sig, tuple(manifests)))
    records.sort()
    extra_cli: list[tuple[str, tuple[Any, ...]]] = []
    if cli_root != families_root and cli_root.is_dir():
        with os.scandir(cli_root) as cli_it:
            for fam in cli_it:
                cli_path = Path(fam.path) / "cli.json"
                try:
                    cst = cli_path.stat()
                except OSError:
                    continue
                extra_cli.append((fam.name, _file_fingerprint(cli_path, cst, cutoff_ns)))
        extra_cli.sort()
    return (tuple(records), tuple(extra_cli))


def manifest_entries(repository: Path) -> tuple[Any, ...]:
    """Catalog entries for ``repository / 'families'``, cached against manifest and CLI declaration stats."""
    _import_repository(repository)
    import trtmc_benchmark.catalog as catalog_mod
    from tensorrt_model_connect import family_cli as family_cli_mod

    families_dir = repository / "families"
    cacheable = (
        families_dir.is_dir()
        and getattr(catalog_mod.ManifestCatalog, "__module__", None) == "trtmc_benchmark.catalog"
        and getattr(catalog_mod.ManifestCatalog, "__qualname__", None) == "ManifestCatalog"
        and getattr(catalog_mod.ManifestCatalog.entries, "__qualname__", None)
        == "ManifestCatalog.entries"
        and getattr(catalog_mod.ManifestCatalog._load, "__qualname__", None)
        == "ManifestCatalog._load"
        and getattr(catalog_mod.family_build_spec, "__qualname__", None) == "family_build_spec"
        and getattr(catalog_mod._parallel_sizes, "__qualname__", None) == "_parallel_sizes"
        and getattr(catalog_mod.default_operation, "__qualname__", None) == "default_operation"
        and getattr(family_cli_mod.load_family_cli, "__module__", None)
        == "tensorrt_model_connect.family_cli"
        and getattr(family_cli_mod.load_family_cli, "__qualname__", None) == "load_family_cli"
    )
    if not cacheable:
        return tuple(catalog_mod.ManifestCatalog(families_dir).entries())
    families_root = families_dir.resolve()
    cli_root = family_cli_mod._root().resolve()
    cache_key = (families_root, cli_root)
    sig = (
        _manifest_catalog_signature(families_root, cli_root),
        tuple(sorted(catalog_mod.supported_tasks())),
    )
    cached = _MANIFEST_CATALOG_CACHE.get(cache_key)
    if cached is not None and cached[0] == sig:
        return cached[1]
    entries = tuple(catalog_mod.ManifestCatalog(families_dir).entries())
    if len(_MANIFEST_CATALOG_CACHE) >= _MANIFEST_CATALOG_CACHE_MAX and cache_key not in _MANIFEST_CATALOG_CACHE:
        _MANIFEST_CATALOG_CACHE.clear()
    _MANIFEST_CATALOG_CACHE[cache_key] = (sig, entries)
    return entries


def catalog_profiles(repository: Path) -> list[Any]:
    """Ready catalog profiles, excluding L0 smoke and regression variants (release coverage rule)."""
    return [
        entry
        for entry in manifest_entries(repository)
        if entry.status == "ready" and not smoke_variant(entry.name, entry.hf_id)
    ]


def _reference_backend(operation: str, task: str) -> str:
    """``reference`` where a generic adapter serves the operation, else ``unsupported``."""
    return (
        "reference"
        if operation in HF_OPERATIONS and task not in NO_GENERIC_TASKS
        else "unsupported"
    )


def _suite(
    reference: str | Mapping[str, Any],
    profile: str,
    catalog_request: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """A suite definition; ``catalog_request`` (config/models ``request``) states controls the catalog request
    leaves to each side's default, in every suite built on that request (the suite's own request wins). A null
    there removes the control from every such request: the model takes it on neither side."""
    if isinstance(reference, Mapping):
        suite = dict(reference)
        if (suite.get("source") or {}).get("kind") == "catalog_testcase" and not suite[
            "source"
        ].get("profile"):
            suite["source"] = {**suite["source"], "profile": profile}  # the profile's own testcases
    elif reference == "catalog":
        suite = {
            "suite": f"{profile}-catalog",
            "version": 1,
            "source": {"kind": "catalog_testcase", "profile": profile},
            "selection": {"method": "first", "count": 1},
        }
    else:
        suite = load_suite(reference)
    if suite.pop("base", None) == "catalog":  # samples override the profile's catalog request
        suite["base_profile"] = profile
    on_catalog = (
        suite.get("base_profile") or (suite.get("source") or {}).get("kind") == "catalog_testcase"
    )
    if catalog_request and on_catalog:
        suite["request"] = {**dict(catalog_request), **dict(suite.get("request") or {})}
    return suite


def model_suite(reference: str | Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    """``_suite`` for a resolved model (its catalog profile and stated catalog request)."""
    return _suite(reference, model["catalog_profile"], model.get("catalog_request"))


def _absolute(
    names: list[Any], definitions: Mapping[str, Any], testcase: Mapping[str, Any], quantized: bool
) -> list[dict[str, Any]]:
    """Absolute-accuracy benchmarks (config/tasks.yaml ``benchmarks``; a model may name one with
    overrides, ``{name: gsm8k, limit: 300}``) as the model runs them: the chat route when its catalog
    request uses the chat template, the quantization or sampling gate, and one repetition per seed
    when the catalog request samples (top_k 1 is greedy)."""
    sampled = (
        float(testcase.get("temperature") or 0.0) > 0.0 and int(testcase.get("top_k") or 0) != 1
    )
    items = []
    for entry in names:
        overrides = dict(entry) if isinstance(entry, Mapping) else {"name": entry}
        name = overrides.pop("name", None)
        if not isinstance(name, str) or name not in definitions:
            raise ConfigError(f"unknown absolute-accuracy benchmark {name!r}")
        item = {**definitions[name], **overrides}
        gates = {
            "quantized": item.pop("quantized_gate", None),
            "sampled": item.pop("sampled_gate", None),
        }
        seeds = item.pop("seeds_when_sampled", [1, 2, 3])
        if sampled:
            item.update(gate=gates["sampled"] or item["gate"], seeds=list(seeds))
        elif quantized and gates["quantized"]:
            item["gate"] = gates["quantized"]
            item.pop(
                "mismatched_precision_gate", None
            )  # the quantization tolerance covers the precision too
        if item.get(
            "window"
        ):  # a forecast window (ETTh1): the model's columns, context, and horizon
            suite = item["suite_definition"]
            suite = load_suite(suite) if isinstance(suite, str) else dict(suite)
            window = {**dict(suite["source"].get("window") or {}), **item.pop("window")}
            item["suite_definition"] = {**suite, "source": {**suite["source"], "window": window}}
        item.setdefault("endpoint", "chat" if testcase.get("use_chat_template") else "completions")
        items.append(item)
    return items


def _definition(path: Path) -> Any:
    """A definition file's YAML. One that cannot be read or parsed is a ConfigError: an error of its profile alone,
    which the catalog listing (``selection.catalog``) and a campaign's other profiles survive."""
    try:
        return load_yaml_cached(path)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ConfigError(f"{path}: {error}") from error


def _family_contract(reference: Any, families: Path, model: Any) -> Any:
    if not isinstance(reference, str):
        raise ConfigError("family_contract must name a relative JSON file")
    relative = Path(reference)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".json":
        raise ConfigError("family_contract must name a JSON file inside the model family")
    try:
        manifest = Path(model.manifest_path).resolve()
        family = manifest.parent.parent.parent
        if (
            family.parent != families.resolve()
            or family.name != model.family
            or manifest.parent != family / "tests" / "manifests"
        ):
            raise ConfigError("family_contract requires a manifest in the declared model family")
        path = (family / relative).resolve()
        if not path.is_relative_to(family) or not path.is_file():
            raise ConfigError(
                "family_contract must resolve to a regular file inside the model family"
            )
        return json.loads(path.read_text(encoding="utf-8"))
    except ConfigError:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        raise ConfigError(f"cannot read family_contract {reference!r}: {error}") from error


def _supplementary_check(entry: Mapping[str, Any], families: Path, model: Any) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise ConfigError("supplementary checks must be mappings")
    if "family_contract" not in entry:
        return dict(entry)
    if set(entry) != {"family_contract"}:
        raise ConfigError("family_contract must be a single relative JSON file reference")
    check = _family_contract(entry["family_contract"], families, model)
    if (
        not isinstance(check, dict)
        or not isinstance(check.get("check"), str)
        or not check["check"].strip()
        or "family_contract" in check
    ):
        raise ConfigError("family_contract must contain one named supplementary check")
    return check


def profile_override(profile: str, root: Path = CONFIG_ROOT) -> dict[str, Any]:
    """A profile's own configuration (config/models/<profile>.yaml). Whether a profile runs is not part of it:
    config/exclusions.yaml decides that (``selection``)."""
    path = root / "models" / f"{profile}.yaml"
    override = (_definition(path) if path.is_file() else None) or {}
    if not isinstance(override, dict):
        raise ConfigError(f"{path} must contain a mapping")
    override = configuration(override)
    if "exclude" in override:
        raise ConfigError(
            f"{profile}: exclude belongs in config/exclusions.yaml, not in the profile's configuration"
        )
    return copy.deepcopy(override)


def _catalog_manifest(entry: Any) -> Mapping[str, Any]:
    return _load_json_cached(Path(entry.model.manifest_path))


def qualified_as(profile: str, entries: Mapping[str, Any]) -> str:
    """The configuration a quantized profile is qualified as: its model's ready profile of the highest precision
    (``highest_precision_sibling``), else the profile itself (not quantized, or nothing ranks higher)."""
    if not _catalog_manifest(entries[profile]).get("quantization"):
        return profile
    return highest_precision_sibling(profile, entries)


def highest_precision_sibling(profile: str, entries: Mapping[str, Any]) -> str:
    """The model's ready profile of the highest precision (``PRECISION_RANK``; the same family and Task, and the
    same name apart from precision and quantization, so qwen35-9b for qwen35-9b-nvfp4), else the profile itself."""

    def stem(name: str) -> str:
        return "-".join(part for part in name.split("-") if part not in PRECISION_NAME_PARTS)

    def rank(manifest: Mapping[str, Any]) -> int:
        return PRECISION_RANK.get(manifest.get("quantization") or manifest.get("precision"), 0)

    own, manifest = entries[profile].model, _catalog_manifest(entries[profile])
    own_family, own_task, own_stem = own.family, own.task, stem(profile)
    best, best_rank = profile, rank(manifest)
    matches = [
        (name, entry)
        for name, entry in entries.items()
        if name != profile
        and entry.model.family == own_family
        and entry.model.task == own_task
        and stem(name) == own_stem
    ]
    for name, entry in sorted(matches, key=lambda pair: pair[0]):
        candidate = rank(_catalog_manifest(entry))
        if candidate > best_rank:
            best, best_rank = name, candidate
    return best


def resolve_model(
    profile: str, environment: Environment, root: Path = CONFIG_ROOT
) -> dict[str, Any]:
    repository = environment.path("repo")
    entries = {entry.name: entry for entry in catalog_profiles(repository)}
    tasks = load_tasks(root)
    return _resolve_model_from_entries(profile, environment, root, entries, tasks)


def _resolve_model_from_entries(
    profile: str,
    environment: Environment,
    root: Path,
    entries: Mapping[str, Any],
    tasks: Mapping[str, Any],
) -> dict[str, Any]:
    repository = environment.path("repo")
    if profile not in entries:
        raise ConfigError(f"{profile} is not a ready catalog profile")
    catalog_model = entries[
        profile
    ].model  # what ManifestCatalog.resolve returns, without reading every manifest again
    manifest = _catalog_manifest(entries[profile])
    if catalog_model.task not in tasks["tasks"]:
        raise ConfigError(f"no Task defaults for {catalog_model.task!r} ({profile})")
    override = profile_override(profile, root)
    base = qualified_as(profile, entries)
    # A precision variant without a configuration of its own (an fp16 bundle of an fp32 model) takes its
    # highest-precision sibling's, as a quantized profile takes its base's: the family adapter and benchmarks.
    sibling = base if base != profile or override else highest_precision_sibling(profile, entries)
    if (
        sibling != profile
    ):  # the sibling's configuration under the profile's own; the candidate stays the profile's
        inherited = profile_override(sibling, root)
        inherited.pop("candidate", None)
        inherited.pop("capacity_limits", None)  # the sibling's build size, not this candidate's
        override = deep_merge(inherited, override)
    task_config = deep_merge(
        configuration(tasks["defaults"]), configuration(tasks["tasks"][catalog_model.task])
    )
    config = deep_merge(task_config, override)
    candidate = dict(config.get("candidate", {}))
    # Quantized candidates (the catalog's `quantization`, or a quantized checkpoint declared in
    # config/models) are held to the benchmarks' quantization gates.
    quantization = candidate.get("quantization") or manifest.get("quantization")
    operation = config.get("operation") or entries[profile].operation
    reference = dict(config.get("reference", {}))
    backend = reference.pop("backend", "auto")
    if backend == "auto":  # a family's own native pipeline serves any operation
        # ``not_covered``: a native pipeline the harness cannot run yet (the reason is reported): not-covered.
        backend = (
            "unsupported"
            if reference.get("not_covered")
            else "reference"
            if reference.get("adapter")
            else _reference_backend(operation, catalog_model.task)
        )
    native_manifest = manifest
    if base != profile:
        native_manifest = _catalog_manifest(entries[base])
        if entries[base].model.hf_id != catalog_model.hf_id and not reference.get("model"):
            # A pre-quantized checkpoint (an -FP8 or -NVFP4 repository): the native reference loads the base's.
            reference.update(
                model=entries[base].model.hf_id, revision=entries[base].model.hf_revision or None
            )
    trust_remote_code = bool(
        native_manifest.get("trust_remote_code", False) or reference.pop("trust_remote_code", False)
    )
    candidate_precision = catalog_model.precision
    # One immutable checkpoint for the bundle and the native reference: the catalog pin, else
    # config/models' (the build then uses it too); without either both sides load the cached snapshot.
    revision = catalog_model.hf_revision or candidate.pop("revision", None) or None
    build = dict(candidate.pop("build", None) or {})
    if revision and not manifest.get("hf_revision"):
        build["hf_revision"] = revision
    if build:  # a bundle other than the catalog's: its own name, so the catalog bundle is never served instead
        build.setdefault("name", f"{profile}-qual")

    task_benchmarks = tasks.get("benchmarks") or {}
    config_benchmarks = config.get("benchmarks") or {}
    absolute_names = list(config.get("absolute") or [])
    definitions: dict[str, Any] = {}
    for entry in absolute_names:
        name = entry.get("name") if isinstance(entry, Mapping) else entry
        if not isinstance(name, str) or name in definitions:
            continue
        in_task, in_config = name in task_benchmarks, name in config_benchmarks
        if in_task and in_config:
            if isinstance(task_benchmarks[name], Mapping) and isinstance(
                config_benchmarks[name], Mapping
            ):
                definitions[name] = deep_merge(task_benchmarks[name], config_benchmarks[name])
            else:
                definitions[name] = copy.deepcopy(config_benchmarks[name])
        elif in_config:
            definitions[name] = copy.deepcopy(config_benchmarks[name])
        elif in_task:
            definitions[name] = copy.deepcopy(task_benchmarks[name])
    # A quantized profile answers the benchmarks on its base's route (chat or completions), as the base does; the
    # sampling stays its own catalog request's, the request its server starts from.
    testcase = {
        **(manifest.get("testcases") or [{}])[0],
        "use_chat_template": (native_manifest.get("testcases") or [{}])[0].get("use_chat_template"),
    }
    absolute = _absolute(absolute_names, definitions, testcase, bool(quantization))
    for (
        item
    ) in absolute:  # gold suites: the suite definition, with the benchmark's request settings
        if item.get("metric"):
            if not item.get("suite_definition"):  # a benchmark whose suite each profile states
                raise ConfigError(
                    f"{profile}: benchmark {item.get('suite')!r} names no suite_definition; the "
                    "profile's own configuration states its suite"
                )
            suite = _suite(item["suite_definition"], profile, config.get("request"))
            if item.get(
                "request"
            ):  # a null removes the suite's field (a Task that declares no such config)
                own = item.pop("request")
                request = {**suite.get("request", {}), **own}
                # config/models' nulls stay: building the suite removes them from the catalog request too.
                suite = {
                    **suite,
                    "request": {
                        key: value
                        for key, value in request.items()
                        if value is not None or key not in own
                    },
                }
            for option in SUITE_INPUT_OPTIONS:
                if item.get(option):
                    suite = {**suite, option: item.pop(option)}
            item["suite_definition"] = suite
    supplementary = [
        _supplementary_check(item, repository / "families", catalog_model)
        for item in config.get("supplementary", [])
    ]
    if config.get("accuracy_source") not in (None, "none"):
        raise ConfigError(f"{profile}: accuracy_source may only be `none` (Perf only)")
    if config.get("accuracy_source") == "none":
        if not config.get("accuracy_note"):
            raise ConfigError(
                f"{profile}: accuracy_source none needs an accuracy_note (why no accuracy applies)"
            )
        accuracy_source, absolute, supplementary = "none", [], []
    elif absolute or supplementary:
        accuracy_source = "absolute"
    else:  # reported as an error: the Task's contract is not implemented yet
        accuracy_source = "missing"

    policy = dict(config["performance"])
    if "family_contract" in policy:
        keys = {"output_grader", "output_grader_params"}
        if keys.intersection(override.get("performance") or {}):
            raise ConfigError(
                "performance.family_contract cannot be mixed with inline grading settings"
            )
        check = _family_contract(
            policy.pop("family_contract"), repository / "families", catalog_model
        )
        if (
            not isinstance(check, dict)
            or set(check) != keys
            or not isinstance(check["output_grader"], str)
            or not check["output_grader"].strip()
            or not isinstance(check["output_grader_params"], dict)
        ):
            raise ConfigError(
                "performance.family_contract requires only output_grader and output_grader_params"
            )
        # Replacing the pair prevents a Task's default parameters from reaching a different grader.
        policy.update(check)
    # The fixed request is timed in the native mode the quality runs use, unless the profile names its own.
    policy.setdefault("reference_modes", [reference.get("mode", "eager")])
    if isinstance(policy["suite"], Mapping) and policy["suite"].get("from_benchmark"):
        # The first problem of one of the model's benchmarks (a catalog testcase that is no workload,
        # for example a 28-value time series against a 512-step model).
        name = policy["suite"]["from_benchmark"]
        source = next(
            (item for item in absolute if item.get("suite") == name or item.get("name") == name),
            None,
        )
        if source is None or not isinstance(source.get("suite_definition"), Mapping):
            raise ConfigError(
                f"{profile}: performance.suite.from_benchmark {name!r} is not one of its gold suites"
            )
        policy["suite"] = {
            **source["suite_definition"],
            "suite": f"{profile}-{name}-first",
            "selection": {"method": "first", "count": 1},
        }
    policy["suite"] = _suite(policy["suite"], profile, config.get("request"))
    reference_model = reference.pop("model", None)
    reference_revision = reference.pop("revision", None) or (None if reference_model else revision)
    for key in ("precision", "timing_precision", "accuracy_precision"):
        if key in reference and reference[key] is not None:
            raw_prec = reference[key]
            if not isinstance(raw_prec, str) or raw_prec not in PRECISIONS:
                raise ConfigError(
                    f"{profile}: reference.{key} must be one of {', '.join(PRECISIONS)}, got {raw_prec!r}"
                )
    for key in ("compile_probe_timeout_s", "compile_request_timeout_s"):
        if key in reference and reference[key] is not None:
            raw_budget = reference[key]
            if (
                isinstance(raw_budget, bool)
                or not isinstance(raw_budget, (int, float))
                or not (raw_budget == raw_budget)
                or raw_budget in (float("inf"), float("-inf"))
                or float(raw_budget) <= 0
            ):
                raise ConfigError(
                    f"{profile}: reference.{key} must be positive seconds, got {raw_budget!r}"
                )
            reference[key] = float(raw_budget)
    size = checkpoint_bytes(
        reference_model or catalog_model.hf_id, reference_revision
    )  # the native's checkpoint
    task_measurement = task_config["performance"]["measurement"]
    if (
        size
        and size > LARGE_CHECKPOINT_BYTES
        and task_measurement["requests"] > LARGE_MODEL_MEASUREMENT["requests"]
    ):
        # The class replaces the Task's measurement; the profile's own measurement settings still apply on top.
        stated = (override.get("performance") or {}).get("measurement") or {}
        policy["measurement"] = deep_merge(LARGE_MODEL_MEASUREMENT, stated)
        policy["measurement_reason"] = (
            f"checkpoint {size / 2**30:.0f} GiB > {LARGE_CHECKPOINT_BYTES / 2**30:.0f} GiB"
        )
    bundle = f"{build.get('name', profile)}/{build.get('bundle', catalog_model.bundle_name)}"
    return {
        "model": profile,
        "catalog_profile": profile,
        "operation": operation,
        "family": catalog_model.family,
        **({"qualified_as": base} if base != profile else {}),
        **({"catalog_request": dict(config["request"])} if config.get("request") else {}),
        "task": catalog_model.task,
        "candidate": {
            "bundle": bundle,
            "precision": candidate_precision,
            "build": build,
            "manifest": str(catalog_model.manifest_path),
            "checkpoint": catalog_model.hf_id,
            "revision": revision,
            "quantization": quantization,
            "max_sequence_length": build.get("max_sequence_length")
            or catalog_model.build_settings.get("max_sequence_length"),
            **candidate,
        },
        "reference": {
            **reference,
            **({"model": reference_model} if reference_model else {}),
            "revision": reference_revision,
            "backend": backend,
            "precision": reference.get("precision") or "fp32",
            "perf_precision": candidate_precision if candidate_precision in PRECISIONS else "bf16",
            "trust_remote_code": trust_remote_code,
        },
        "accuracy_source": accuracy_source,
        **({"accuracy_note": str(config["accuracy_note"])} if accuracy_source == "none" else {}),
        "absolute": absolute,
        "supplementary": supplementary,
        **({"coverage": str(config["coverage"])} if config.get("coverage") else {}),
        **(
            {"capacity_limits": capacity_limits(profile, config["capacity_limits"])}
            if config.get("capacity_limits")
            else {}
        ),
        "performance": policy,
        **(
            {"service_metrics": dict(config["service_metrics"])}
            if config.get("service_metrics")
            else {}
        ),
    }


_DEFAULT_RESOLVE_MODEL = resolve_model


def capacity_limits(profile: str, limits: Any) -> dict[str, str]:
    """``capacity_limits``: GPU architecture (the platform fingerprint's ``gpu_arch``, e.g. ``sm110``) -> why the
    candidate cannot be built or run there. Such a platform reports the profile as blocked by device capacity."""
    if not isinstance(limits, Mapping) or not all(
        isinstance(key, str) and key.startswith("sm") and str(value).strip()
        for key, value in limits.items()
    ):
        raise ConfigError(f"{profile}: capacity_limits maps GPU architectures (sm110) to a reason")
    return {key: str(value).strip() for key, value in limits.items()}


def manifest_hf_dependencies(model: Mapping[str, Any]) -> list[tuple[str, str | None]]:
    """Pinned ``(repo_id, revision)`` pairs declared in the candidate manifest's ``hf_dependencies``."""
    manifest_path = (model.get("candidate") or {}).get("manifest")
    if not manifest_path:
        return []
    try:
        raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, Mapping):
        return []
    raw_deps = raw.get("hf_dependencies")
    if not isinstance(raw_deps, list):
        return []
    dependencies: list[tuple[str, str | None]] = []
    for entry in raw_deps:
        if not isinstance(entry, Mapping):
            continue
        repo_id = entry.get("repo_id")
        if isinstance(repo_id, str) and repo_id.strip():
            revision = entry.get("revision")
            dependencies.append((repo_id.strip(), str(revision).strip() if revision else None))
    return dependencies


def checkpoints(model: Mapping[str, Any]) -> set[str]:
    """Hugging Face repositories a model's run downloads: checkpoint, reference model, and hf_dependencies."""
    names = {model["candidate"].get("checkpoint"), model.get("reference", {}).get("model")}
    names.update(repo for repo, _ in manifest_hf_dependencies(model))
    return {name for name in names if name and not str(name).startswith("/")}
