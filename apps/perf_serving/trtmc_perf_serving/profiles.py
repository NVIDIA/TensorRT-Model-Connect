# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve a benchmark catalog profile/testcase into serving inputs.

Using the same resolution as ``trtmc-bench`` keeps the served base request, the
bundle identity checks, and the load-generator payloads identical to the
one-shot performance matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from trtmc_benchmark.catalog import ManifestCatalog, resolve_case
from trtmc_benchmark.types import ModelDescriptor

_UNUSED_BUNDLE = Path("/nonexistent/reference-only.bundle")


@dataclass(frozen=True)
class ServingProfile:
    model: ModelDescriptor
    testcase: str
    operation: str
    worker_request: Mapping[str, Any]
    task: str | None = None

    @property
    def base_request(self) -> Mapping[str, Any]:
        return self.worker_request["request"]


_BASE_CONTROL_KEY_MAP = {
    "height": "height",
    "width": "width",
    "image_height": "height",
    "image_width": "width",
    "num_steps": "num_steps",
    "num_inference_steps": "num_steps",
    "cfg_scale": "cfg_scale",
    "guidance_scale": "guidance_scale",
    "seed": "seed",
    "temperature": "temperature",
    "top_k": "top_k",
    "top_p": "top_p",
    "min_p": "min_p",
    "repetition_penalty": "repetition_penalty",
    "max_new_tokens": "max_new_tokens",
    "use_chat_template": "use_chat_template",
    "enable_thinking": "enable_thinking",
    "language": "language",
    "task": "task",
    "source_language": "source_language",
    "target_language": "target_language",
    "num_frames": "num_frames",
    "fps": "fps",
    "duration_s": "duration_s",
}


def _testcase_control_defaults(
    model: ModelDescriptor, case_name: str | None, *, operation: str | None = None
) -> dict[str, Any]:
    """Extract non-media request controls from a manifest testcase when a dataset suite supplies the inputs."""
    from trtmc_benchmark.catalog import _select_testcase

    testcase = _select_testcase(model, case_name)
    raw: dict[str, Any] = {}
    sources: list[Mapping[str, Any]] = []
    if operation == "generate_image" and isinstance(
        getattr(model, "build_settings", None), Mapping
    ):
        sources.append(model.build_settings)
    sources.append(testcase)
    for source in sources:
        for key, value in source.items():
            mapped = _BASE_CONTROL_KEY_MAP.get(key)
            if mapped and value is not None:
                raw[mapped] = value
    return raw


def resolve_profile(
    selector: str,
    *,
    manifest_root: Path | None,
    testcase: str | None = None,
    operation: str | None = None,
    selected_task: str | None = None,
    bundle: Path | None = None,
    runtime_root: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    request_optional: bool = False,
) -> ServingProfile:
    """``request_optional`` (a server whose clients send whole requests, or a dataset suite using ``base_profile``):
    a testcase whose media/prompt asset is absent still resolves, keeping declared scalar control defaults."""
    model = ManifestCatalog(manifest_root).resolve(selector)
    case = resolve_case(
        model,
        bundle or _UNUSED_BUNDLE,
        case_name=testcase,
        operation=operation,
        selected_task=selected_task,
        overrides=overrides,
        bundle_only=request_optional,
    )
    if case.request_error:
        controls = (
            _testcase_control_defaults(model, testcase, operation=case.operation)
            if request_optional
            else {}
        )
        case = replace(case, request_error=None, request={**controls, **dict(case.request or {})})
    if overrides:
        request_overrides = {
            key.removeprefix("request."): value
            for key, value in overrides.items()
            if key.startswith("request.")
        }
        if request_overrides:
            merged = {**dict(case.request or {}), **request_overrides}
            case = replace(case, request={k: v for k, v in merged.items() if v is not None})
    request = case.with_values(runtime_root=runtime_root or Path("/")).worker_request()
    if runtime_root is None:
        request.pop("runtime_root")
    return ServingProfile(
        model=model,
        testcase=case.testcase_name,
        operation=case.operation,
        worker_request=request,
        task=case.selected_task or model.task,
    )
