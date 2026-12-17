# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned dynamic Gated DeltaNet kernels bound through the TVM-FFI BYOK contract."""

from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path
import sysconfig
from typing import Any

import tensorrt_model_connect.byok as byok
from tensorrt_model_connect.build import cmake_prefixes
from tensorrt_model_connect.byok import add_kernel


def _runtime_root() -> Path:
    roots = [*cmake_prefixes(), Path(byok.__file__).resolve().parent / "bin"]
    platlib = sysconfig.get_path("platlib")
    if platlib:
        roots.append(Path(platlib) / "tensorrt_model_connect/bin")
    for root in roots:
        for directory in (root, root / "lib", root / "lib64"):
            if (directory / "libtrtmc_model_qwen4_moe.so").is_file() and (
                directory / "libtrtmc_byok_tvm_ffi.so"
            ).is_file():
                return directory.resolve()
    raise FileNotFoundError(
        "Qwen4-MoE dynamic GDN kernels require libtrtmc_model_qwen4_moe.so and "
        "libtrtmc_byok_tvm_ffi.so; install the native wheel or include the native "
        "build directory in CMAKE_PREFIX_PATH"
    )


@cache
def _libraries(root: Path) -> tuple[ctypes.CDLL, Path]:
    family = root / "libtrtmc_model_qwen4_moe.so"
    bridge = root / "libtrtmc_byok_tvm_ffi.so"
    library = ctypes.CDLL(str(family), mode=ctypes.RTLD_GLOBAL)
    initialize = library.trtmc_qwen4_moe_initialize_gdn_kernels
    initialize.argtypes = []
    initialize.restype = ctypes.c_char_p
    error = initialize()
    if error is not None:
        raise RuntimeError(error.decode("utf-8", errors="replace"))
    return library, bridge


def gdn_kernels_available() -> bool:
    """Return True when the native TVM-FFI BYOK GDN kernel library is loadable."""
    try:
        _libraries(_runtime_root())
    except (FileNotFoundError, OSError, AttributeError, RuntimeError):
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

    _, bridge = _libraries(_runtime_root())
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
