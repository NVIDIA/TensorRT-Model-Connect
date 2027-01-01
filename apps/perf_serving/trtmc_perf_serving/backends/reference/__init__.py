# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python reference backend: one adapter per operation, same request schema as the worker."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ..base import BackendError, BackendUnavailable, Invocation
from .registry import (
    ADAPTER_CAPABILITIES,
    ADAPTER_SPECS,
    NO_GENERIC_TASKS,
    TEXT_SOURCE_TASKS,
    accepts_token_ids,
    generic_adapter_registry,
    supported_operations,
    supports_generic_reference,
)

__all__ = [
    "ADAPTER_CAPABILITIES",
    "ADAPTER_SPECS",
    "NO_GENERIC_TASKS",
    "TEXT_SOURCE_TASKS",
    "ReferenceBackend",
    "accepts_token_ids",
    "generic_adapter_registry",
    "strict_recompiles",
    "supported_operations",
    "supports_generic_reference",
]

if TYPE_CHECKING:
    from .common import ReferenceSpec

_ADAPTERS = ADAPTER_SPECS


def strict_recompiles(*args: Any, **kwargs: Any) -> Any:
    from .common import strict_recompiles as _strict_recompiles

    return _strict_recompiles(*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name == "common":
        import importlib

        return importlib.import_module(f"{__name__}.common")
    if name in {"MODES", "NativeHost", "ReferenceSpec"}:
        from . import common

        return getattr(common, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _family_adapter(path: str) -> type:
    """``Adapter`` of a family's native pipeline file (model-specific code stays in its family; it gets this
    backend's mechanics as ``Adapter(spec, host)``, see ``NativeHost``)."""
    import importlib.util
    import sys

    file = Path(path).resolve()
    if not file.is_file():
        raise BackendUnavailable(f"family native adapter not found: {file}")
    name = f"trtmc_family_native_{file.parent.parent.name}"  # families/<family>/reference/adapter.py
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "Adapter"):
        raise BackendUnavailable(f"{file} defines no Adapter")
    return module.Adapter


_TOKENIZER_INIT_KEYS = (
    "do_lower_case",
    "strip_accents",
    "clean_up_tokenization_spaces",
    "legacy",
    "use_fast",
    "add_bos_token",
    "add_eos_token",
    "padding_side",
    "truncation_side",
)
_IMAGE_PROCESSOR_KEYS = (
    "do_resize",
    "size",
    "do_rescale",
    "rescale_factor",
    "do_normalize",
    "image_mean",
    "image_std",
    "min_pixels",
    "max_pixels",
    "resample",
    "use_fast",
)
_FEATURE_EXTRACTOR_KEYS = (
    "sampling_rate",
    "feature_size",
    "n_fft",
    "hop_length",
    "chunk_length",
    "do_normalize",
)


def _compact_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)) and len(value) <= 16:
        return [_compact_scalar(v) for v in value]
    if isinstance(value, Mapping) and len(value) <= 16:
        return {str(k): _compact_scalar(v) for k, v in value.items()}
    return str(value)[:160]


def _chat_template_meta(obj: Any) -> dict[str, Any]:
    template = getattr(obj, "chat_template", None)
    if isinstance(template, str) and template:
        return {
            "has_chat_template": True,
            "chat_template_sha256": hashlib.sha256(template.encode("utf-8", errors="replace")).hexdigest()[:16],
        }
    return {"has_chat_template": bool(template)}


def _describe_tokenizer(tokenizer: Any) -> dict[str, Any] | None:
    if tokenizer is None:
        return None
    info: dict[str, Any] = {"class": type(tokenizer).__name__}
    for attr in (
        "name_or_path",
        "is_fast",
        "vocab_size",
        "do_lower_case",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "unk_token_id",
        "add_bos_token",
        "add_eos_token",
    ):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            info[attr] = _compact_scalar(val)
    init_kwargs = getattr(tokenizer, "init_kwargs", None)
    if isinstance(init_kwargs, Mapping):
        subset = {k: _compact_scalar(init_kwargs[k]) for k in _TOKENIZER_INIT_KEYS if k in init_kwargs}
        if subset:
            info["init_kwargs"] = subset
            if "do_lower_case" not in info and "do_lower_case" in subset:
                info["do_lower_case"] = subset["do_lower_case"]
    backend_tok = getattr(tokenizer, "backend_tokenizer", None)
    normalizer = getattr(backend_tok, "normalizer", None) if backend_tok is not None else None
    if normalizer is not None:
        norm_meta: dict[str, Any] = {"class": type(normalizer).__name__}
        try:
            state = normalizer.__getstate__()
            full_cfg: str | None = None
            if isinstance(state, (bytes, bytearray)):
                full_cfg = state.decode("utf-8", errors="replace")
            elif state is not None:
                full_cfg = str(state)
            if full_cfg is not None:
                norm_meta["config_sha256"] = hashlib.sha256(full_cfg.encode("utf-8", errors="replace")).hexdigest()[:16]
                norm_meta["config_len"] = len(full_cfg)
                norm_meta["config"] = full_cfg[:300]
        except Exception:  # noqa: BLE001 - informational tokenizer metadata
            pass
        info["normalizer"] = norm_meta
    info.update(_chat_template_meta(tokenizer))
    return info


def _describe_processor(processor: Any) -> dict[str, Any] | None:
    if processor is None:
        return None
    info: dict[str, Any] = {"class": type(processor).__name__}
    name_or_path = getattr(processor, "name_or_path", None)
    if name_or_path is not None:
        info["name_or_path"] = str(name_or_path)
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        img_meta: dict[str, Any] = {"class": type(img_proc).__name__}
        for attr in _IMAGE_PROCESSOR_KEYS:
            val = getattr(img_proc, attr, None)
            if val is not None:
                img_meta[attr] = _compact_scalar(val)
        info["image_processor"] = img_meta
    feat_ext = getattr(processor, "feature_extractor", None)
    if feat_ext is not None:
        feat_meta: dict[str, Any] = {"class": type(feat_ext).__name__}
        for attr in _FEATURE_EXTRACTOR_KEYS:
            val = getattr(feat_ext, attr, None)
            if val is not None:
                feat_meta[attr] = _compact_scalar(val)
        info["feature_extractor"] = feat_meta
    info.update(_chat_template_meta(processor))
    return info


def _preprocessing_identity(adapter: Any) -> dict[str, Any]:
    if adapter is None:
        return {}
    out: dict[str, Any] = {}
    try:
        tok = getattr(adapter, "tokenizer", None)
        proc = getattr(adapter, "processor", None)
        if tok is None and proc is not None:
            tok = getattr(proc, "tokenizer", None)
        tok_meta = _describe_tokenizer(tok)
        if tok_meta:
            out["tokenizer"] = tok_meta
        proc_meta = _describe_processor(proc)
        if proc_meta:
            out["processor"] = proc_meta
    except Exception:  # noqa: BLE001 - preprocessing identity must never break serving
        return {}
    return out


class ReferenceBackend:
    def __init__(self, spec: ReferenceSpec) -> None:
        from .common import MODES, NativeHost

        if not spec.adapter:
            if spec.operation not in _ADAPTERS:
                raise BackendUnavailable(
                    f"no Python reference adapter for {spec.operation!r}; supported: {', '.join(supported_operations())}")
            if not supports_generic_reference(spec.operation, spec.task):
                raise BackendUnavailable(
                    f"task {spec.task!r} requires a family reference adapter (--reference-adapter); "
                    f"the generic {spec.operation!r} adapter cannot serve it"
                )
        if spec.mode not in MODES:
            raise BackendUnavailable(f"mode must be one of {MODES}")
        import importlib

        if spec.adapter:
            adapter_cls = _family_adapter(spec.adapter)
        else:
            module_name, class_name = _ADAPTERS[spec.operation]
            adapter_cls = getattr(importlib.import_module(f"{__name__}.{module_name}"), class_name)
        self.operation = spec.operation
        self._spec = spec
        from ...platform import apply_deterministic_numerics, runtime_numerics

        def _safe_runtime_numerics() -> dict[str, Any]:
            try:
                return dict(runtime_numerics())
            except Exception as exc:  # noqa: BLE001 - informational runtime metadata must not abort serving startup
                return {"numerics_probe_error": f"{type(exc).__name__}: {exc}"[:200]}

        if spec.deterministic:  # before loading so kernels are selected under these settings
            pre_numerics: dict[str, Any] = {"deterministic": True, **apply_deterministic_numerics()}
        else:
            pre_numerics = {"deterministic": False, **_safe_runtime_numerics()}
        if spec.mode == "compile":
            strict_recompiles()
        self._adapter = adapter_cls(spec, NativeHost()) if spec.adapter else adapter_cls(spec)
        resolved_numerics = {"deterministic": bool(spec.deterministic), **_safe_runtime_numerics()}
        if resolved_numerics != pre_numerics:
            resolved_numerics["requested_before_adapter_init"] = pre_numerics
        self._numerics = resolved_numerics
        try:
            self._preprocessing = _preprocessing_identity(self._adapter)
        except Exception as exc:  # noqa: BLE001 - informational preprocessing metadata must not abort serving startup
            self._preprocessing = {"preprocessing_probe_error": f"{type(exc).__name__}: {exc}"[:200]}

    def describe(self) -> Mapping[str, Any]:
        spec = self._spec
        return {"backend": "reference", "operation": spec.operation, "model": spec.model,
                "revision": spec.revision, "precision": spec.precision, "mode": spec.mode,
                "adapter": type(self._adapter).__name__, "timing_scope": "task-call-wall",
                "input_preparation_included": True, "input_file_decode_included": False,
                "artifact_write_included": False, "numerics": dict(self._numerics),
                **dict(self._preprocessing)}

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Invocation:
        """Timed like the TRTMC public Task call: input preparation, model call, and output decoding.
        As on the TRTMC side, decoding the input files happens before the timer and writing the output
        evidence (arrays, sha256) after it; the adapter's model-only time stays in ``model_only_ms``.

        A compile reference that fails, or whose compiled modules never ran, stops serving
        (``BackendUnavailable``): its later answers would not all come from compiled code. Its answers report
        ``compiled_graphs`` and ``graph_breaks`` so far."""
        import time

        from .common import compile_counts, preload_inputs, release_inputs, synchronize, write_artifacts

        compiled = self._spec.mode == "compile"
        preload_inputs(request)
        try:
            synchronize()
            started = time.perf_counter()
            invocation = self._adapter.invoke(request, artifact_base)
            synchronize()
            total_ms = (time.perf_counter() - started) * 1000.0
        except BackendError:  # the request's own fault, in any mode
            raise
        except Exception as error:
            if compiled:  # the traceback to the server log; the error's first line to the client
                logging.getLogger(__name__).exception("the torch.compile reference failed")
                first_line = next(iter(str(error).strip().splitlines()), "")
                raise BackendUnavailable(f"torch.compile reference failed: {type(error).__name__}: {first_line}"[:500]) \
                    from error
            raise
        finally:
            release_inputs()
        extra = {**dict(invocation.extra or {}), "model_only_ms": invocation.model_call_ms}
        no_model_call = bool(extra.pop("_no_model_call", False))
        if compiled:
            extra.update(compile_counts())
            if not no_model_call and not extra["compiled_graphs"]:
                raise BackendUnavailable("torch.compile reference compiled no graph: its compiled modules did not run")
        return Invocation(write_artifacts(invocation.observation), total_ms, extra)

    def close(self) -> None:
        close = getattr(self._adapter, "close", None)
        if close is not None:
            close()
        self._adapter = None
