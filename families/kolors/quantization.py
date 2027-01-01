# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Kolors ChatGLM encoder projections.

No FP8 checkpoint of the Kolors text encoder exists, so ``quantization="fp8"``
quantizes the published fp16 weights while the engine is built. Nothing derived
from the weights is stored: the weight scales and the static activation scales
are both computed on every build.

Recipe (W8A8, per-tensor scales, max calibration): the q/k/v, attention output,
``dense_h_to_4h`` (gate and up) and ``dense_4h_to_h`` (down) projections of all
28 layers. The embedding, RMS normalizations, rotary positions, attention core,
SwiGLU and the residual stream stay as in the fp16 build.

Weight scale ``max(amax(W) / 448, 2**-24)``. The activation scale of each
projection is ``amax(input) / 448`` over the calibration prompts in
``calibration_prompts.json`` (image prompts written for this family, stored as
ChatGLM token IDs), measured by an FP32 PyTorch forward pass of the checkpoint
at build time. q/k/v read one input and share its scale. Each quantized
projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul (fp16 output)
    FP8 weight -> Dequantize(fp16) -------------^
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
QUANTIZATIONS = ("fp8",)
CALIBRATION_FILENAME = "calibration_prompts.json"
# Projections of one layer: the scale name suffix and the quantized weights that read it.
PROJECTIONS = {
    "self_attention.query_key_value": (
        "self_attention.q_proj",
        "self_attention.k_proj",
        "self_attention.v_proj",
    ),
    "self_attention.dense": ("self_attention.o_proj",),
    "mlp.dense_h_to_4h": ("mlp.dense_h_to_4h",),
    "mlp.dense_4h_to_h": ("mlp.dense_4h_to_h",),
}


def calibration_token_ids(path: Path | None = None) -> list[list[int]]:
    """The committed calibration prompts as ChatGLM token IDs."""
    path = path or Path(__file__).parent / CALIBRATION_FILENAME
    prompts = json.loads(path.read_text(encoding="utf-8"))["prompts"]
    return [[int(token) for token in prompt["token_ids"]] for prompt in prompts]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max())
    if not math.isfinite(amax):
        raise ValueError("kolors weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def calibrate(weights, cfg, token_batches, *, device=None) -> dict[str, float]:
    """Input amax of every quantized projection over ``token_batches``.

    Runs the ChatGLM encoder in FP32 PyTorch one layer at a time over all
    sequences, so each layer's weights are copied to the device once. Returns
    ``{"encoder.layers.N.<projection>": amax}`` with the keys of ``PROJECTIONS``.
    """
    import torch

    if not token_batches or any(not ids for ids in token_batches):
        raise ValueError("kolors calibration needs non-empty token sequences")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    width, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    kv_heads, head_dim, rotary_dim = cfg["num_key_value_heads"], cfg["head_dim"], cfg["rotary_dim"]
    eps, ffn = cfg["layernorm_epsilon"], cfg["ffn_hidden_size"]

    def load(name):
        return torch.from_numpy(np.ascontiguousarray(weights[name], dtype=np.float32)).to(device)

    def norm(x, gamma):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma

    inverse = 1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    longest = max(len(ids) for ids in token_batches)
    angles = torch.arange(longest, dtype=torch.float32)[:, None] * inverse[None]
    cos = angles.cos().repeat_interleave(2, -1).to(device)
    sin = angles.sin().repeat_interleave(2, -1).to(device)
    signs = torch.tensor([-1.0, 1.0], device=device).repeat(rotary_dim // 2)
    order = torch.arange(rotary_dim, device=device) ^ 1

    def rotate(x):  # [heads, length, head_dim], adjacent rotary pairs on the first half
        length = x.shape[1]
        part = x[..., :rotary_dim]
        rotated = part * cos[:length] + part[..., order] * signs * sin[:length]
        return torch.cat([rotated, x[..., rotary_dim:]], -1)

    table = load("embedding.word_embeddings.weight")
    hidden = [table[torch.tensor(ids, device=device)] for ids in token_batches]
    del table
    amax = {}
    with torch.inference_mode():
        for layer in range(cfg["num_layers"]):
            prefix = f"encoder.layers.{layer}."
            w = {
                name: load(prefix + name)
                for name in (
                    "input_layernorm.weight",
                    "self_attention.q_proj.weight",
                    "self_attention.q_proj.bias",
                    "self_attention.k_proj.weight",
                    "self_attention.k_proj.bias",
                    "self_attention.v_proj.weight",
                    "self_attention.v_proj.bias",
                    "self_attention.o_proj.weight",
                    "post_attention_layernorm.weight",
                    "mlp.dense_h_to_4h.weight",
                    "mlp.dense_4h_to_h.weight",
                )
            }
            seen = dict.fromkeys(PROJECTIONS, 0.0)
            for index, x in enumerate(hidden):
                length = x.shape[0]
                source = norm(x, w["input_layernorm.weight"])
                seen["self_attention.query_key_value"] = max(
                    seen["self_attention.query_key_value"], float(source.abs().max())
                )
                q, k, v = (
                    (
                        source @ w[f"self_attention.{n}_proj.weight"].T
                        + w[f"self_attention.{n}_proj.bias"]
                    )
                    .view(length, count, head_dim)
                    .transpose(0, 1)
                    for n, count in (("q", heads), ("k", kv_heads), ("v", kv_heads))
                )
                q, k = rotate(q), rotate(k)
                k = k.repeat_interleave(heads // kv_heads, 0)
                v = v.repeat_interleave(heads // kv_heads, 0)
                score = (q @ k.transpose(1, 2)) * head_dim**-0.5
                causal = torch.ones(length, length, dtype=torch.bool, device=device).triu(1)
                context = score.masked_fill(causal, float("-inf")).softmax(-1) @ v
                context = context.transpose(0, 1).reshape(length, width)
                seen["self_attention.dense"] = max(
                    seen["self_attention.dense"], float(context.abs().max())
                )
                x = x + context @ w["self_attention.o_proj.weight"].T
                source = norm(x, w["post_attention_layernorm.weight"])
                seen["mlp.dense_h_to_4h"] = max(
                    seen["mlp.dense_h_to_4h"], float(source.abs().max())
                )
                gate, value = (source @ w["mlp.dense_h_to_4h.weight"].T).split(ffn, -1)
                act = torch.nn.functional.silu(gate) * value
                seen["mlp.dense_4h_to_h"] = max(seen["mlp.dense_4h_to_h"], float(act.abs().max()))
                hidden[index] = x + act @ w["mlp.dense_4h_to_h.weight"].T
            del w
            for name, value in seen.items():
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"kolors calibration gave no usable range for {prefix}{name}")
                amax[prefix + name] = value
    return amax


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection weight."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, config: trt.IBuilderConfig) -> None:
        """Keep layer names in the plan so the FP8 GEMMs can be checked."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    def _scalar(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def linear(self, network, x, weight, name: str):
        """``x @ weight.T`` as an FP8 GEMM whose Dequantize writes the dtype of ``x``."""
        packed, weight_scale = quantize_fp8_weight(weight)
        packed = packed.reshape((1,) * (len(x.shape) - 2) + packed.shape)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(
            constant, self._scalar(network, weight_scale), x.dtype
        ).get_output(0)
        a_scale = self._scalar(network, self.input_scales[name])
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, x.dtype).get_output(0)
        return network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def encoder_quantization(weights, cfg, quantization: str, token_batches=None) -> QuantContext:
    """The FP8 recipe for the loaded checkpoint, calibrated now."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"kolors quantization must be none or fp8, not {quantization!r}")
    amax = calibrate(weights, cfg, token_batches or calibration_token_ids())
    input_scales = {}
    for layer in range(cfg["num_layers"]):
        prefix = f"encoder.layers.{layer}."
        for source, targets in PROJECTIONS.items():
            for target in targets:
                input_scales[prefix + target] = amax[prefix + source] / FP8_E4M3_MAX
    return QuantContext(input_scales)
