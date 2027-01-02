# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 self-quantization of the IDEFICS language model at build time.

No FP8 checkpoint of IDEFICS exists, so ``quantization="mxfp8"`` quantizes the
original BF16 checkpoint while each decoder plan is built. Nothing derived from
the weights is stored: the weights are quantized one projection at a time and
the activation scales are computed by TensorRT at run time.

Recipe (``PROJECTIONS``): the q, k, v, o, gate, up and down projections of every
LLaMA decoder layer and of every gated cross-attention layer. The CLIP tower,
the Perceiver resampler, the token embeddings, the language-model heads and the
norms keep BF16.

Format (W8A8 MXFP8): FP8 E4M3 values with one power-of-two (E8M0) scale per 32
inputs. Weight block scale ``2 ** ceil(log2(amax / 448))`` (no clipping; an
all-zero block gets scale 1). Activations go through ``add_dynamic_quantize``
(block 32, E8M0 scales) on every call, so no calibration data or stored scale
file is needed. Each projection becomes::

    activation + 2**-100 -> DynamicQuantize -> Dequantize -> MatMul (BF16 output)
    FP8 weight, E8M0 block scales -----------> Dequantize ---^

The added ``2**-100`` leaves every BF16 activation above ``2**-91`` unchanged
(it is below half a BF16 step there; smaller values in a block with a normal
maximum round to zero in FP8 anyway). It keeps an all-zero block away from a
zero E8M0 scale: TensorRT 11.5 returns NaN for such a block when the input
shape is static (the image-feature input of the cross-attention k and v).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

import ml_dtypes
import numpy as np
import tensorrt as trt
import torch

FP8_E4M3_MAX = 448.0
MX_BLOCK = 32
E8M0_BIAS = 127
ZERO_BLOCK_OFFSET = 2.0**-100
QUANTIZATIONS = ("mxfp8",)
# Module stems under ``model.layers.N.`` and ``model.gated_cross_attn_layers.N.``.
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "cross_attn.q_proj",
    "cross_attn.k_proj",
    "cross_attn.v_proj",
    "cross_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_NAME = re.compile(
    r"^model\.(?:layers|gated_cross_attn_layers)\.\d+\.("
    + "|".join(re.escape(stem) for stem in PROJECTIONS)
    + ")$"
)


def is_projection(module_name: str) -> bool:
    """Whether ``module_name`` is a language-model projection of the recipe."""
    return _NAME.match(module_name) is not None


def quantize_mxfp8_weight(weight) -> tuple[np.ndarray, np.ndarray]:
    """E4M3 bytes ``[out, in]`` and E8M0 block-scale bytes ``[out, in / 32]`` of ``weight``."""
    tensor = torch.as_tensor(np.asarray(weight, dtype=np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    if tensor.ndim != 2 or tensor.shape[1] % MX_BLOCK:
        raise ValueError(
            f"IDEFICS MXFP8 needs a [out, in] weight with in % 32 == 0, got {tuple(tensor.shape)}"
        )
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("IDEFICS weight has a nonfinite value and cannot be quantized")
    rows, columns = tensor.shape
    blocks = tensor.reshape(rows, columns // MX_BLOCK, MX_BLOCK)
    amax = blocks.abs().amax(dim=-1).double()
    ratio = amax / FP8_E4M3_MAX
    exponent = torch.ceil(torch.log2(torch.where(ratio > 0, ratio, torch.ones_like(ratio))))
    # Make the exponent exact: the smallest e with 2 ** e >= ratio.
    exponent = torch.where(torch.exp2(exponent - 1) >= ratio, exponent - 1, exponent)
    exponent = torch.where(torch.exp2(exponent) < ratio, exponent + 1, exponent)
    exponent = torch.where(amax > 0, exponent, torch.zeros_like(exponent))
    exponent = exponent.clamp(-E8M0_BIAS, E8M0_BIAS)
    scale = torch.exp2(exponent).float()
    scaled = (blocks / scale[..., None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    codes = scaled.reshape(rows, columns).to(torch.float8_e4m3fn).view(torch.uint8)
    scale_bytes = (exponent + E8M0_BIAS).to(torch.uint8)
    return (
        np.ascontiguousarray(codes.cpu().numpy()),
        np.ascontiguousarray(scale_bytes.cpu().numpy()),
    )


@dataclass
class QuantContext:
    """The projections built as MXFP8 GEMMs; owns the bytes until serialization."""

    projections: frozenset = frozenset(PROJECTIONS)
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep per-layer names in the plan so the FP8 GEMMs can be checked."""
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def quantized(self, module_name: str) -> bool:
        match = _NAME.match(module_name)
        return match is not None and match.group(1) in self.projections

    def project(self, net, x, weight, module_name):
        """``x @ weight.T`` for token rows ``x`` ``[rows, in]``; the output has the type of ``x``."""
        if len(x.shape) != 2:
            raise ValueError(f"IDEFICS MXFP8 projection {module_name} expects token rows")
        codes, scales = quantize_mxfp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive += [codes, scales]
        w = net.add_constant(
            codes.shape, trt.Weights(trt.DataType.FP8, codes.ctypes.data, codes.size)
        )
        s = net.add_constant(
            scales.shape, trt.Weights(trt.DataType.E8M0, scales.ctypes.data, scales.size)
        )
        w = net.add_dequantize(w.get_output(0), s.get_output(0), x.dtype)
        w.axis = 1
        offset = np.full((1, 1), ZERO_BLOCK_OFFSET, dtype=ml_dtypes.bfloat16)
        self.keep_alive.append(offset)
        offset = net.add_constant((1, 1), trt.Weights(trt.bfloat16, offset.ctypes.data, 1))
        if x.dtype != trt.bfloat16:
            raise ValueError(f"IDEFICS MXFP8 projection {module_name} expects BF16 activations")
        x = net.add_elementwise(x, offset.get_output(0), trt.ElementWiseOperation.SUM).get_output(0)
        q = net.add_dynamic_quantize(x, 1, MX_BLOCK, trt.DataType.FP8, trt.DataType.E8M0)
        a = net.add_dequantize(q.get_output(0), q.get_output(1), x.dtype)
        a.axis = 1
        return net.add_matrix_multiply(
            a.get_output(0),
            trt.MatrixOperation.NONE,
            w.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def language_quantization(quantization: str) -> QuantContext:
    """The recipe for ``quantization``."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"IDEFICS quantization must be none or mxfp8, not {quantization!r}")
    return QuantContext()
