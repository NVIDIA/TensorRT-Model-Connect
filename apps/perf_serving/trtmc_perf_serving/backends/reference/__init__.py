# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python reference backend: one adapter per operation, same request schema as the worker."""

from __future__ import annotations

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
        self._numerics: dict[str, Any] = {"deterministic": False}
        if spec.deterministic:  # before loading so kernels are selected under these settings
            from ...platform import apply_deterministic_numerics

            self._numerics = {"deterministic": True, **apply_deterministic_numerics()}
        if spec.mode == "compile":
            strict_recompiles()
        self._adapter = adapter_cls(spec, NativeHost()) if spec.adapter else adapter_cls(spec)

    def describe(self) -> Mapping[str, Any]:
        spec = self._spec
        return {"backend": "reference", "operation": spec.operation, "model": spec.model,
                "revision": spec.revision, "precision": spec.precision, "mode": spec.mode,
                "adapter": type(self._adapter).__name__, "timing_scope": "task-call-wall",
                "input_preparation_included": True, "input_file_decode_included": False,
                "artifact_write_included": False, "numerics": dict(self._numerics)}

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
