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
            family = directory / "libtrtmc_model_olmo_hybrid.so"
            if not family.is_file():
                continue
            staged_family = family.absolute()
            resolved_family = family.resolve()
            for candidate_dir in (directory, resolved_family.parent):
                bridge = candidate_dir / "libtrtmc_byok_tvm_ffi.so"
                if bridge.is_file():
                    return staged_family, bridge.absolute()
            raise _ByokUnavailableError(
                f"Selected Olmo Hybrid runtime at {directory} was built without "
                "libtrtmc_byok_tvm_ffi.so"
            )
    raise _ByokUnavailableError(
        "Olmo Hybrid dynamic GDN kernels require libtrtmc_model_olmo_hybrid.so and "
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
                    f"Could not load Olmo Hybrid native library at {family}: {resolved_error}"
                ) from resolved_error
        else:
            raise _ByokUnavailableError(
                f"Could not load Olmo Hybrid native library at {family}: {load_error}"
            ) from load_error
    has_gdn = getattr(library, "trtmc_olmo_hybrid_has_gdn_kernels", None)
    advertises_gdn = False
    if has_gdn is not None:
        has_gdn.argtypes = []
        has_gdn.restype = ctypes.c_int
        if int(has_gdn()) == 0:
            raise _ByokUnavailableError(
                f"Olmo Hybrid native library at {family} was built without TVM-FFI BYOK GDN kernels"
            )
        advertises_gdn = True
    initialize = getattr(library, "trtmc_olmo_hybrid_initialize_gdn_kernels", None)
    if initialize is None:
        raise _ByokUnavailableError(
            f"Olmo Hybrid native library at {family} does not export TVM-FFI BYOK GDN kernels"
        )
    for export in ("trtmc_olmo_hybrid_gdn_workspace_bytes", "__tvm_ffi_olmo_hybrid_gdn_forward"):
        if getattr(library, export, None) is None:
            if advertises_gdn:
                raise RuntimeError(
                    f"Olmo Hybrid native library at {family} advertises BYOK GDN support "
                    f"but does not export {export}"
                )
            raise _ByokUnavailableError(
                f"Olmo Hybrid native library at {family} does not export {export}"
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
        library, "trtmc_olmo_hybrid_initialize_gdn_kernels_from_bridge", None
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


def gdn_workspace_bytes(
    max_tokens: int, num_heads: int, key_dim: int, value_dim: int
) -> int:
    """Query exact scratch workspace bytes required for dynamic sequences 1..max_tokens."""
    if (
        max_tokens <= 0
        or max_tokens > (1 << 31) - 1
        or num_heads <= 0
        or num_heads > (1 << 31) - 1
        or key_dim <= 0
        or key_dim > (1 << 31) - 1
        or value_dim <= 0
        or value_dim > (1 << 31) - 1
    ):
        raise ValueError(
            f"Invalid Olmo Hybrid GDN workspace dimensions: max_tokens={max_tokens}, "
            f"num_heads={num_heads}, key_dim={key_dim}, value_dim={value_dim}"
        )
    family, bridge = _resolve_libraries()
    library, _ = _libraries(family, bridge)
    query = library.trtmc_olmo_hybrid_gdn_workspace_bytes
    query.argtypes = [ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    query.restype = ctypes.c_int64
    size = int(query(max_tokens, num_heads, key_dim, value_dim))
    if size <= 0:
        raise RuntimeError(
            f"Could not size Olmo Hybrid GDN workspace for max_tokens={max_tokens}, "
            f"num_heads={num_heads}, key_dim={key_dim}, value_dim={value_dim}"
        )
    return size


def add_gdn_forward(
    network: Any,
    *,
    qkv: Any,
    gate: Any,
    a_raw: Any,
    b_raw: Any,
    conv_state_in: Any,
    conv_w: Any,
    a_log: Any,
    dt_bias: Any,
    norm_w: Any,
    state_in: Any,
    num_heads: int,
    key_dim: int,
    value_dim: int,
    kernel_size: int,
    scale_beta: bool,
    max_tokens: int,
    norm_eps: float = 1e-5,
) -> tuple[Any, Any, Any]:
    """Add one dynamic Olmo Hybrid Gated DeltaNet TVM-FFI BYOK layer to ``network``.

    Accepts ``[T, ...]`` BF16 inputs for any dynamic ``1 <= T <= max_tokens`` and returns
    ``(gated_out [T, num_heads * value_dim], present_conv [kernel_size - 1, conv_width],
    present_state [num_heads, key_dim, value_dim])``.
    """
    import tensorrt as trt

    if qkv.dtype != trt.bfloat16:
        raise ValueError(f"Unsupported Olmo Hybrid GDN activation dtype: {qkv.dtype}")

    family, bridge_path = _resolve_libraries()
    _, bridge = _libraries(family, bridge_path)
    ws_bytes = gdn_workspace_bytes(max_tokens, num_heads, key_dim, value_dim)

    out, present_conv, present_state = add_kernel(
        network,
        plugin_library=bridge,
        kernel_name="olmo_hybrid.gdn_forward_v1",
        inputs=[
            qkv,
            gate,
            a_raw,
            b_raw,
            conv_state_in,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            state_in,
        ],
        output_specs=[
            {"dims": "same_as_input_1", "dtype": "bfloat16"},
            {"dims": "same_as_input_4", "dtype": "bfloat16"},
            {"dims": "same_as_input_9", "dtype": "float32"},
        ],
        workspace_bytes=ws_bytes,
        extra_args=[
            {"type": "int", "value": int(num_heads)},
            {"type": "int", "value": int(key_dim)},
            {"type": "int", "value": int(value_dim)},
            {"type": "int", "value": int(kernel_size)},
            {"type": "int", "value": 1 if scale_beta else 0},
            {"type": "float", "value": float(norm_eps)},
        ],
    )
    return out, present_conv, present_state
