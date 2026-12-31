# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Platform identity of a serving environment.

``fingerprint`` holds what changes reference numerics (GPU architecture, framework
and CUDA versions) and identifies where a result was measured; ``host_details`` is recorded for
traceability only.
"""

from __future__ import annotations

import importlib.metadata
import platform as _platform
import socket
from typing import Any

# Libraries whose kernels or defaults affect reference outputs; absent ones are skipped.
NUMERIC_PACKAGES = ("torch", "transformers", "diffusers", "timm", "nemo_toolkit", "accelerate")


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def fingerprint() -> dict[str, Any]:
    import torch

    value: dict[str, Any] = {"packages": {name: _version(name) for name in NUMERIC_PACKAGES if _version(name)},
                             "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        value["gpu_arch"] = f"sm{major}{minor}"
    else:
        value["gpu_arch"] = "cpu"
    return value


def host_details() -> dict[str, Any]:
    import torch

    details: dict[str, Any] = {"hostname": socket.gethostname(), "python": _platform.python_version(),
                               "machine": _platform.machine()}
    if torch.cuda.is_available():
        details["gpu_name"] = torch.cuda.get_device_name(0)
        try:
            import pynvml

            pynvml.nvmlInit()
            details["driver"] = pynvml.nvmlSystemGetDriverVersion()
        except Exception:  # noqa: BLE001 - driver version is informational
            pass
    return details


def _safe_bool_attr(obj: Any, attr: str) -> tuple[bool | None, str | None]:
    if obj is None:
        return False, None
    try:
        return bool(getattr(obj, attr, False)), None
    except Exception as exc:  # noqa: BLE001 - PyTorch mixed per-operator precision getters can raise RuntimeError
        return None, f"{type(exc).__name__}: {exc}"[:200]


def _safe_str_attr(obj: Any, attr: str) -> str | None:
    if obj is None:
        return None
    try:
        value = getattr(obj, attr, None)
    except Exception:  # noqa: BLE001 - informational per-operator precision getter
        return None
    return str(value) if value is not None else None


def runtime_numerics() -> dict[str, Any]:
    """Effective PyTorch numerical execution flags for the active serving process."""
    import torch

    cuda_backends = getattr(torch.backends, "cuda", None)
    matmul = getattr(cuda_backends, "matmul", None)
    cudnn = getattr(torch.backends, "cudnn", None)
    matmul_tf32, matmul_err = _safe_bool_attr(matmul, "allow_tf32")
    cudnn_tf32, cudnn_err = _safe_bool_attr(cudnn, "allow_tf32")
    cudnn_det, _ = _safe_bool_attr(cudnn, "deterministic")
    cudnn_bench, _ = _safe_bool_attr(cudnn, "benchmark")

    per_op: dict[str, str] = {}
    matmul_prec = _safe_str_attr(matmul, "fp32_precision")
    if matmul_prec is not None:
        per_op["matmul_fp32_precision"] = matmul_prec
    cudnn_conv_prec = _safe_str_attr(getattr(cudnn, "conv", None), "fp32_precision")
    if cudnn_conv_prec is not None:
        per_op["cudnn_conv_fp32_precision"] = cudnn_conv_prec
    cudnn_rnn_prec = _safe_str_attr(getattr(cudnn, "rnn", None), "fp32_precision")
    if cudnn_rnn_prec is not None:
        per_op["cudnn_rnn_fp32_precision"] = cudnn_rnn_prec

    per_op_values = [v.lower() for v in per_op.values()]
    if matmul_tf32 is True or cudnn_tf32 is True or any(v == "tf32" for v in per_op_values):
        tf32_effective: bool | None = True
    elif matmul_tf32 is False and cudnn_tf32 is False:
        tf32_effective = False
    elif per_op_values and all(v == "ieee" for v in per_op_values) and matmul_tf32 is not True and cudnn_tf32 is not True:
        tf32_effective = False
    else:
        tf32_effective = None

    numerics: dict[str, Any] = {
        "tf32": tf32_effective,
        "matmul_allow_tf32": matmul_tf32,
        "cudnn_allow_tf32": cudnn_tf32,
        "cudnn_deterministic": cudnn_det,
        "cudnn_benchmark": cudnn_bench,
    }
    numerics.update(per_op)
    if matmul_err:
        numerics["matmul_allow_tf32_error"] = matmul_err
    if cudnn_err:
        numerics["cudnn_allow_tf32_error"] = cudnn_err
    if hasattr(torch, "get_float32_matmul_precision"):
        try:
            numerics["float32_matmul_precision"] = str(torch.get_float32_matmul_precision())
        except Exception:  # noqa: BLE001 - informational runtime flag
            pass
    if hasattr(torch, "are_deterministic_algorithms_enabled"):
        try:
            numerics["deterministic_algorithms_enabled"] = bool(torch.are_deterministic_algorithms_enabled())
        except Exception:  # noqa: BLE001 - informational runtime flag
            pass
    return numerics


def apply_deterministic_numerics() -> dict[str, Any]:
    """Deterministic numerics (``serve --deterministic``): no TF32, deterministic kernels."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
    return {
        **runtime_numerics(),
        "tf32": False,
        "cudnn_deterministic": True,
        "deterministic_algorithms": "warn_only",
        "float32_matmul_precision": "highest",
    }
