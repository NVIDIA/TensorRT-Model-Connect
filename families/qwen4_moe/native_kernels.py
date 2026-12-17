# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned dynamic Gated DeltaNet kernels bound through the TVM-FFI BYOK contract."""

from __future__ import annotations

import ctypes
from functools import cache
import os
from pathlib import Path
import shutil
import sys
import sysconfig
from typing import Any

import tensorrt_model_connect.byok as byok
from tensorrt_model_connect.build import cmake_prefixes
from tensorrt_model_connect.byok import add_kernel


class _ByokUnavailableError(FileNotFoundError):
    """Raised when the selected installation does not provide TVM-FFI BYOK GDN support."""


def _search_roots() -> list[Path]:
    roots: list[Path] = []

    def _add(path: Path) -> None:
        if path not in roots:
            roots.append(path)

    all_cmake = list(cmake_prefixes())
    sys_prefix = Path(sys.prefix)
    explicit_env = bool(os.environ.get("CMAKE_PREFIX_PATH"))
    for prefix in all_cmake:
        if explicit_env or prefix != sys_prefix:
            _add(prefix)
    _add(Path(byok.__file__).resolve().parent / "bin")
    trtmc_bin = shutil.which("trtmc")
    if trtmc_bin:
        for candidate in (Path(trtmc_bin).absolute().parent, Path(trtmc_bin).resolve().parent):
            _add(candidate)
            if candidate.name == "bin":
                _add(candidate.parent)
    for prefix in all_cmake:
        _add(prefix)
    platlib = sysconfig.get_path("platlib")
    if platlib:
        _add(Path(platlib) / "tensorrt_model_connect/bin")
    return roots


def _library_dirs(root: Path) -> tuple[Path, ...]:
    dirs: list[Path] = [root, root / "lib", root / "lib64"]
    multiarch = sysconfig.get_config_var("MULTIARCH")
    if multiarch:
        dirs.append(root / "lib" / multiarch)
    return tuple(dirs)


def _resolve_libraries() -> tuple[Path, Path]:
    for root in _search_roots():
        for directory in _library_dirs(root):
            family = directory / "libtrtmc_model_qwen4_moe.so"
            if not family.is_file():
                continue
            staged_family = family.absolute()
            resolved_family = family.resolve()
            for candidate_dir in (directory, resolved_family.parent):
                bridge = candidate_dir / "libtrtmc_byok_tvm_ffi.so"
                if bridge.is_file():
                    return staged_family, bridge.absolute()
            raise _ByokUnavailableError(
                f"Selected Qwen4-MoE runtime at {directory} was built without "
                "libtrtmc_byok_tvm_ffi.so"
            )
    raise _ByokUnavailableError(
        "Qwen4-MoE dynamic GDN kernels require libtrtmc_model_qwen4_moe.so and "
        "libtrtmc_byok_tvm_ffi.so; install the native wheel, add the native build "
        "directory to PATH (with trtmc), or set CMAKE_PREFIX_PATH"
    )


def _runtime_root() -> Path:
    _, bridge = _resolve_libraries()
    return bridge.parent


@cache
def _libraries(family: Path, bridge: Path) -> tuple[ctypes.CDLL, Path]:
    try:
        library = ctypes.CDLL(str(family), mode=ctypes.RTLD_LOCAL)
    except OSError as load_error:
        resolved = family.resolve()
        if resolved != family:
            try:
                library = ctypes.CDLL(str(resolved), mode=ctypes.RTLD_LOCAL)
            except OSError as resolved_error:
                raise _ByokUnavailableError(
                    f"Could not load Qwen4-MoE native library at {family}: {resolved_error}"
                ) from resolved_error
        else:
            raise _ByokUnavailableError(
                f"Could not load Qwen4-MoE native library at {family}: {load_error}"
            ) from load_error
    has_gdn = getattr(library, "trtmc_qwen4_moe_has_gdn_kernels", None)
    advertises_gdn = False
    if has_gdn is not None:
        has_gdn.argtypes = []
        has_gdn.restype = ctypes.c_int
        if int(has_gdn()) == 0:
            raise _ByokUnavailableError(
                f"Qwen4-MoE native library at {family} was built without TVM-FFI BYOK GDN kernels"
            )
        advertises_gdn = True
    initialize = getattr(library, "trtmc_qwen4_moe_initialize_gdn_kernels", None)
    if initialize is None:
        raise _ByokUnavailableError(
            f"Qwen4-MoE native library at {family} does not export TVM-FFI BYOK GDN kernels"
        )
    if getattr(library, "__tvm_ffi_qwen4_moe_gdn_forward", None) is None:
        if advertises_gdn:
            raise RuntimeError(
                f"Qwen4-MoE native library at {family} advertises BYOK GDN support "
                "but does not export __tvm_ffi_qwen4_moe_gdn_forward"
            )
        raise _ByokUnavailableError(
            f"Qwen4-MoE native library at {family} does not export __tvm_ffi_qwen4_moe_gdn_forward"
        )
    try:
        bridge_lib = ctypes.CDLL(str(bridge), mode=ctypes.RTLD_LOCAL)
    except OSError as load_error:
        if advertises_gdn:
            raise RuntimeError(
                f"Failed to load provisioned TVM-FFI BYOK bridge at {bridge}: {load_error}"
            ) from load_error
        raise _ByokUnavailableError(
            f"Could not load TVM-FFI BYOK bridge at {bridge}: {load_error}"
        ) from load_error
    for symbol in (
        "trtmc_load_byok_kernel",
        "TVMFFIEnvGetStream",
        "TVMFFIErrorSetRaisedFromCStr",
    ):
        if getattr(bridge_lib, symbol, None) is None:
            if advertises_gdn:
                raise RuntimeError(
                    f"Provisioned TVM-FFI BYOK bridge at {bridge} does not export {symbol}"
                )
            raise _ByokUnavailableError(
                f"TVM-FFI BYOK bridge at {bridge} does not export {symbol}"
            )
    init_from_bridge = getattr(
        library, "trtmc_qwen4_moe_initialize_gdn_kernels_from_bridge", None
    )
    if init_from_bridge is not None:
        init_from_bridge.argtypes = [ctypes.c_char_p]
        init_from_bridge.restype = ctypes.c_char_p
        error = init_from_bridge(str(bridge).encode("utf-8"))
    else:
        initialize.argtypes = []
        initialize.restype = ctypes.c_char_p
        error = initialize()
    if error is not None:
        raise RuntimeError(error.decode("utf-8", errors="replace"))
    try:
        import tensorrt as trt
    except ImportError as import_error:
        raise _ByokUnavailableError("TensorRT Python package is not installed") from import_error
    if trt.get_plugin_registry().get_creator("TvmFfiKernel", "2", "") is None:
        raise _ByokUnavailableError(
            "Active TensorRT plugin registry does not expose TvmFfiKernel v2"
        )
    return library, bridge


def ensure_gdn_kernels() -> tuple[ctypes.CDLL, Path]:
    """Load and initialize the native TVM-FFI BYOK GDN kernel library, raising if unavailable."""
    family, bridge = _resolve_libraries()
    return _libraries(family, bridge)


def gdn_kernels_available() -> bool:
    """Return True when the native TVM-FFI BYOK GDN kernel library is loadable."""
    try:
        ensure_gdn_kernels()
    except _ByokUnavailableError:
        return False
    return True


def add_gdn_forward(
    network: Any,
    *,
    qkv: Any,
    z: Any,
    a_proj: Any,
    b_raw: Any,
    history: Any,
    conv_w: Any,
    neg_exp_a: Any,
    dt_bias: Any,
    norm_w: Any,
    state: Any,
    k_heads: int,
    v_heads: int,
    k_dim: int,
    v_dim: int,
    gate_type: str = "sigmoid",
    eps: float = 1e-6,
) -> tuple[Any, Any, Any]:
    """Add one dynamic Gated DeltaNet TVM-FFI BYOK layer to ``network``.

    Accepts dynamic ``[T, ...]`` inputs for any ``T >= 1`` without static unrolling and returns
    ``(gated_out [T, v_heads * v_dim] BF16, new_history [kernel_size - 1, conv_dim] BF16,
    new_state [v_heads, k_dim, v_dim] FP32)``.
    """
    gate_code = {"silu": 0, "sigmoid": 1}.get(gate_type)
    if gate_code is None:
        raise ValueError(f"Unsupported Qwen4-MoE GDN gate_type: {gate_type!r}")

    family, bridge_path = _resolve_libraries()
    _, bridge = _libraries(family, bridge_path)
    out, new_history, new_state = add_kernel(
        network,
        plugin_library=bridge,
        kernel_name="qwen4_moe.gdn_forward_v1",
        inputs=[
            qkv,
            z,
            a_proj,
            b_raw,
            history,
            conv_w,
            neg_exp_a,
            dt_bias,
            norm_w,
            state,
        ],
        output_specs=[
            {"dims": "same_as_input_1", "dtype": "bfloat16"},
            {"dims": "same_as_input_4", "dtype": "bfloat16"},
            {"dims": "same_as_input_9", "dtype": "float32"},
        ],
        workspace_bytes=0,
        extra_args=[
            {"type": "int", "value": int(k_heads)},
            {"type": "int", "value": int(v_heads)},
            {"type": "int", "value": int(k_dim)},
            {"type": "int", "value": int(v_dim)},
            {"type": "int", "value": int(gate_code)},
            {"type": "float", "value": float(eps)},
        ],
    )
    return out, new_history, new_state
