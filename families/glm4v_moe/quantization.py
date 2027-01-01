# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-4.5V FP8 self-quantization of the language-model projections.

``quantization="fp8"`` quantizes the original BF16 checkpoint at build time. The published
``zai-org/GLM-4.5V-FP8`` checkpoint uses dynamic per-token activation scales, which a TensorRT
plan cannot use, so only its layer list is followed: every linear of the language model except
the routers. FP8 weights are never stored in the repository or on the Hub.

Recipe (W8A8, static per-tensor activation scales)
    Quantized in all 46 decoder layers: the q/k/v and output projections of attention, the
    gate/up and down projections of the dense MLP of layer 0 and of the shared expert, and the
    gate/up and down projections of all 128 routed experts. Weight scale: ``max(abs(W)) / 448``
    per projection; the routed experts of a layer share one scale per projection, since a
    per-expert scale makes TensorRT dequantize the weights and run BF16 GEMMs. Activation
    scale: ``amax / 448`` of
    the projection input over real image and text prompts, calibrated once offline with
    ``calibrate_fp8_scales.py`` and read from ``fp8_activation_scales.json`` (keyed by model
    config and final-norm checksum). The routed down-projection scale covers the tokens routed
    to each expert, taking the largest over the experts. A down input whose amax is more than
    20 times the median of its kind is stored as ``null`` and stays BF16.
    Not quantized: the vision encoder and merger, the token embedding, the routers and their
    correction bias, the norms, the final norm and ``lm_head``.

Graph
    ``Quantize``/``Dequantize`` with the static activation scale feeds each quantized matmul,
    and the FP8 weight constant goes through ``Dequantize``, so TensorRT runs FP8 GEMMs with
    BF16 outputs. The routed experts keep their expert-major ``[experts, out, in]`` layout and run
    as FP8 batched GEMMs.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# A down-projection input whose amax exceeds this multiple of its kind's median stays BF16.
OUTLIER_RATIO = 20.0
# Inputs per decoder layer: q/k/v, the attention output, the MLP gate/up (dense, shared and
# routed experts share it), the dense or shared down projection and the routed down projection.
INPUTS = ("qkv", "o", "gate_up", "down", "experts_down")
_DOWN_INPUTS = ("down", "experts_down")
_QUANT_SIDE_TENSORS = ("weight_scale", "weight_scale_inv", "weight_scale_2", "input_scale")


def scale_key(text_config: dict, final_norm: np.ndarray) -> str:
    """Key of a checkpoint in the scale file: model config plus final-norm checksum."""
    norm_sum = float(np.sum(np.asarray(final_norm, dtype=np.float32), dtype=np.float64))
    c = text_config
    return (
        f"glm4v_moe-h{int(c['hidden_size'])}-l{int(c['num_hidden_layers'])}"
        f"-e{int(c['n_routed_experts'])}-i{int(c['moe_intermediate_size'])}-n{norm_sum:.4f}"
    )


def scale_name(layer: int, kind: str) -> str:
    if kind not in INPUTS:
        raise ValueError(f"unknown GLM-4.5V FP8 input {kind!r}")
    return f"layers.{layer}.{kind}"


def expected_names(text_config: dict) -> list[str]:
    """Scale names a complete table holds: no routed experts in the dense first layers."""
    names = []
    for layer in range(int(text_config["num_hidden_layers"])):
        dense = layer < int(text_config["first_k_dense_replace"])
        names += [
            scale_name(layer, kind) for kind in INPUTS if not (dense and kind == "experts_down")
        ]
    return names


def outlier_scales(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace down-input scales above ``OUTLIER_RATIO`` x their kind's median with None."""
    result: dict[str, float | None] = dict(scales)
    for kind in _DOWN_INPUTS:
        suffix = f".{kind}"
        values = [value for name, value in scales.items() if name.endswith(suffix)]
        if not values:
            continue
        limit = OUTLIER_RATIO * statistics.median(values)
        for name, value in scales.items():
            if name.endswith(suffix) and value > limit:
                result[name] = None
    return result


def load_activation_scales(
    text_config: dict, final_norm: np.ndarray, path: Path | None = None
) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint; raise when none exist."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(text_config, final_norm)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated GLM-4.5V FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run families/glm4v_moe/calibrate_fp8_scales.py for this "
            "checkpoint."
        )
    scales = table[key].get("scales")
    if not isinstance(scales, dict):
        raise ValueError(f"GLM-4.5V FP8 scale file has no scales for {key!r}")
    for name in expected_names(text_config):
        if name not in scales:
            raise ValueError(f"GLM-4.5V FP8 scale file has no {name} for {key!r}")
        value = scales[name]
        if value is None and not name.endswith(_DOWN_INPUTS):
            raise ValueError(f"GLM-4.5V FP8 scale file has no scale for {name}")
        if value is not None and not (
            isinstance(value, (int, float)) and np.isfinite(value) and value > 0
        ):
            raise ValueError(f"GLM-4.5V FP8 activation scale of {name} must be finite and positive")
    return scales


def quantize_fp8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize BF16 weights to FP8 e4m3 with one scale ``max(abs(W)) / 448``.

    Return the e4m3 bytes and the dequantize scale as a one-element array.
    """
    import torch

    wide = np.ascontiguousarray(weight).view(np.uint16).astype(np.uint32) << 16
    tensor = torch.from_numpy(wide.view(np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = tensor.abs().amax().reshape(1)
    if not bool(torch.isfinite(amax).all()) or not bool((amax > 0).all()):
        raise ValueError("FP8 weight quantization needs a finite positive amax")
    scale = amax / FP8_E4M3_MAX
    grid = (tensor / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    data = np.ascontiguousarray(grid.view(torch.uint8).cpu().numpy())
    return data, scale.float().cpu().numpy()


@dataclass
class Glm4vMoeFP8Context:
    """Activation scales of one checkpoint and the Q/DQ graph helpers."""

    scales: dict[str, float | None]
    keep_alive: list = field(default_factory=list)

    def input_scale(self, layer: int, kind: str) -> float | None:
        value = self.scales[scale_name(layer, kind)]
        return None if value is None else float(value)

    def _constant(self, network, array: np.ndarray, dtype=None):
        array = np.ascontiguousarray(array)
        self.keep_alive.append(array)
        if dtype is None:
            weights = trt.Weights(array)
        else:
            weights = trt.Weights(dtype, array.ctypes.data, array.size)
        return network.add_constant(array.shape, weights).get_output(0)

    def activation(self, network, tensor, input_scale: float):
        """``Dequantize(Quantize(tensor))`` with the static per-tensor scale."""
        scale = self._constant(network, np.asarray([input_scale], dtype=np.float32))
        quantize = network.add_quantize(tensor, scale, trt.DataType.FP8)
        return network.add_dequantize(quantize.get_output(0), scale, tensor.dtype).get_output(0)

    def weight(self, network, weight: np.ndarray, dtype):
        """The FP8 constant of ``weight`` through ``Dequantize`` to ``dtype``."""
        data, scales = quantize_fp8(weight)
        constant = self._constant(network, data, trt.DataType.FP8)
        scale = self._constant(network, scales.reshape(1).astype(np.float32))
        return network.add_dequantize(constant, scale, dtype).get_output(0)


def refuse_quantized_checkpoint(names) -> None:
    if any(str(name).rsplit(".", 1)[-1] in _QUANT_SIDE_TENSORS for name in names):
        raise ValueError(
            "GLM-4.5V FP8 self-quantization needs the original BF16 checkpoint; this "
            "checkpoint is already quantized"
        )


def quantize_glm4v_moe_fp8(
    root: Path, text_config: dict, final_norm: np.ndarray, scales_path: Path | None = None
) -> Glm4vMoeFP8Context:
    """The FP8 context of the original BF16 checkpoint; raise for a quantized checkpoint."""
    index = json.loads((Path(root) / "model.safetensors.index.json").read_text())
    refuse_quantized_checkpoint(index["weight_map"])
    return Glm4vMoeFP8Context(load_activation_scales(text_config, final_norm, scales_path))
