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
            family = directory / "libtrtmc_model_qwen3_5.so"
            if not family.is_file():
                continue
            staged_family = family.absolute()
            resolved_family = family.resolve()
            for candidate_dir in (directory, resolved_family.parent):
                bridge = candidate_dir / "libtrtmc_byok_tvm_ffi.so"
                if bridge.is_file():
                    return staged_family, bridge.absolute()
            raise _ByokUnavailableError(
                f"Selected Qwen3.5 runtime at {directory} was built without "
                "libtrtmc_byok_tvm_ffi.so"
            )
    raise _ByokUnavailableError(
        "Qwen3.5 dynamic GDN kernels require libtrtmc_model_qwen3_5.so and "
        "libtrtmc_byok_tvm_ffi.so; install the native wheel or include the "
        "native build directory in CMAKE_PREFIX_PATH"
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
                    f"Could not load Qwen3.5 native library at {family}: {resolved_error}"
                ) from resolved_error
        else:
            raise _ByokUnavailableError(
                f"Could not load Qwen3.5 native library at {family}: {load_error}"
            ) from load_error
    has_gdn = getattr(library, "trtmc_qwen3_5_has_gdn_kernels", None)
    advertises_gdn = False
    if has_gdn is not None:
        has_gdn.argtypes = []
        has_gdn.restype = ctypes.c_int
        if int(has_gdn()) == 0:
            raise _ByokUnavailableError(
                f"Qwen3.5 native library at {family} was built without TVM-FFI BYOK GDN kernels"
            )
        advertises_gdn = True
    initialize = getattr(library, "trtmc_qwen3_5_initialize_gdn_kernels", None)
    if initialize is None:
        raise _ByokUnavailableError(
            f"Qwen3.5 native library at {family} does not export TVM-FFI BYOK GDN kernels"
        )
    for export in ("trtmc_qwen3_5_gdn_workspace_bytes", "__tvm_ffi_qwen3_5_gdn_forward"):
        if getattr(library, export, None) is None:
            if advertises_gdn:
                raise RuntimeError(
                    f"Qwen3.5 native library at {family} advertises BYOK GDN support "
                    f"but does not export {export}"
                )
            raise _ByokUnavailableError(
                f"Qwen3.5 native library at {family} does not export {export}"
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
    init_from_bridge = getattr(library, "trtmc_qwen3_5_initialize_gdn_kernels_from_bridge", None)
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


def gdn_kernels_available() -> bool:
    """Return True when the native TVM-FFI BYOK GDN kernel library is loadable."""
    try:
        family, bridge = _resolve_libraries()
        _libraries(family, bridge)
    except _ByokUnavailableError:
        return False
    return True


def gdn_workspace_bytes(max_tokens: int, conv_dim: int, num_heads: int, head_dim: int) -> int:
    """Query exact scratch workspace bytes required for dynamic sequences 1..max_tokens."""
    family, bridge = _resolve_libraries()
    library, _ = _libraries(family, bridge)
    query = library.trtmc_qwen3_5_gdn_workspace_bytes
    query.argtypes = [ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    query.restype = ctypes.c_int64
    size = int(query(max_tokens, conv_dim, num_heads, head_dim))
    if size <= 0:
        raise RuntimeError(
            f"Could not size Qwen3.5 GDN workspace for max_tokens={max_tokens}, "
            f"conv_dim={conv_dim}, num_heads={num_heads}, head_dim={head_dim}"
        )
    return size


def add_gdn_forward(
    network: Any,
    *,
    qkv: Any,
    z: Any,
    a_raw: Any,
    b_raw: Any,
    conv_state_in: Any,
    conv_w: Any,
    conv_bias: Any,
    A: Any,
    dt_bias: Any,
    norm_w: Any,
    ssm_state_in: Any,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_tokens: int,
    gate_type: str = "silu",
    eps: float = 1e-6,
) -> tuple[Any, Any, Any]:
    """Add one dynamic Gated DeltaNet TVM-FFI BYOK layer to ``network``.

    Accepts ``[T, ...]`` inputs for any dynamic ``1 <= T <= max_tokens`` and returns
    ``(gated_norm_out [T, d_inner], present_conv [conv_dim, d_conv],
    present_ssm [num_heads, head_dim, head_dim])``.
    """
    import tensorrt as trt

    dtype_names = {
        trt.float32: "float32",
        trt.float16: "float16",
        trt.bfloat16: "bfloat16",
    }
    if qkv.dtype not in dtype_names:
        raise ValueError(f"Unsupported Qwen3.5 GDN activation dtype: {qkv.dtype}")
    act_name = dtype_names[qkv.dtype]
    gate_code = {"silu": 0, "sigmoid": 1}.get(gate_type)
    if gate_code is None:
        raise ValueError(f"Unsupported Qwen3.5 GDN gate_type: {gate_type!r}")

    family, bridge_path = _resolve_libraries()
    _, bridge = _libraries(family, bridge_path)
    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    ws_bytes = gdn_workspace_bytes(max_tokens, conv_dim, num_heads, head_dim)

    out, present_conv, present_ssm = add_kernel(
        network,
        plugin_library=bridge,
        kernel_name="qwen3_5.gdn_forward_v1",
        inputs=[
            qkv,
            z,
            a_raw,
            b_raw,
            conv_state_in,
            conv_w,
            conv_bias,
            A,
            dt_bias,
            norm_w,
            ssm_state_in,
        ],
        output_specs=[
            {"dims": "same_as_input_1", "dtype": act_name},
            {"dims": "same_as_input_4", "dtype": act_name},
            {"dims": "same_as_input_10", "dtype": "float32"},
        ],
        workspace_bytes=ws_bytes,
        extra_args=[
            {"type": "int", "value": int(num_heads)},
            {"type": "int", "value": int(num_kv_heads)},
            {"type": "int", "value": int(head_dim)},
            {"type": "int", "value": int(gate_code)},
            {"type": "float", "value": float(eps)},
        ],
    )
    return out, present_conv, present_ssm
