# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UniSpeech-SAT FP8 self-quantization of the encoder projections.

No FP8 or NVFP4 UniSpeech-SAT checkpoint exists, so ``quantization="fp8"`` quantizes
the original FP32 checkpoint at build time on the fp16 graph. The exported ONNX graph
(opset 19) gets FP8 ``QuantizeLinear`` / ``DequantizeLinear`` pairs in front of each
quantized projection: the activation passes ``Quantize -> Dequantize(fp16)`` with a
static per-tensor scale, and the weight is stored as FP8 with one scale,
``max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), followed by
``Dequantize(fp16)``. FP8 weights exist only in the temporary graph and the engine.
The activation scales were calibrated once offline with ``calibrate_fp8_scales.py``
(``max(abs(input)) / 448`` over LibriSpeech validation clips) and are read from
``fp8_activation_scales.json``.

Quantized projections (short names, ``N`` is the layer index): ``layer.N.q``, ``k``,
``v``, ``o`` (the attention output), ``fc1`` and ``fc2`` (the feed-forward module) of
every encoder layer. The convolutions, the feature projection, the norms, the
weighted layer sum and the x-vector head stay at their build precision.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
STEMS = ("q", "k", "v", "o", "fc1", "fc2")
ONNX_OPSET = 19
_MODULES = {
    "attention/q_proj": "q",
    "attention/k_proj": "k",
    "attention/v_proj": "v",
    "attention/out_proj": "o",
    "feed_forward/intermediate_dense": "fc1",
    "feed_forward/output_dense": "fc2",
}
_STATE_NAMES = {stem: module.replace("/", ".") for module, stem in _MODULES.items()}
_MATMUL = re.compile(
    r"/unispeech_sat/encoder/layers\.(?P<layer>\d+)/(?P<module>[a-z_]+/[a-z_]+)/MatMul$"
)


def projection_names(layers: int) -> list[str]:
    """Short names of every quantized projection."""
    return [f"layer.{layer}.{stem}" for layer in range(layers) for stem in STEMS]


def state_name(short: str) -> str:
    """Checkpoint weight name of a short projection name."""
    _, layer, stem = short.split(".")
    return f"unispeech_sat.encoder.layers.{layer}.{_STATE_NAMES[stem]}.weight"


def scale_key(state, layers: int = 12, width: int = 768) -> str:
    """Key of this checkpoint's entry in the activation-scale file.

    The model config and the first three biases of the encoder norm tell checkpoints
    apart.
    """
    bias = np.asarray(state["unispeech_sat.encoder.layer_norm.bias"], dtype=np.float32).reshape(-1)[
        :3
    ]
    fingerprint = "_".join(f"{value:+.4f}" for value in bias)
    return f"unispeech_sat-h{width}-l{layers}-{fingerprint}"


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the e4m3 bytes of ``weight`` and its scale ``max(abs(weight)) / 448``."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def load_activation_scales(key: str, layers: int, path: Path | None = None) -> dict[str, float]:
    """Committed activation scales of one checkpoint; raise when the table has none."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated UniSpeech-SAT FP8 activation scales for {key!r}; "
            f"available: {sorted(table)}. Run calibrate_fp8_scales.py for this checkpoint."
        )
    scales = table[key]
    names = projection_names(layers)
    missing = set(names) - set(scales)
    if missing:
        raise ValueError(f"UniSpeech-SAT FP8 scale table misses {sorted(missing)}")
    for name, value in scales.items():
        if not (isinstance(value, float) and np.isfinite(value) and value > 0):
            raise ValueError(f"UniSpeech-SAT FP8 activation scale {name} must be a positive float")
    return {name: float(scales[name]) for name in names}


@dataclass
class QuantContext:
    """FP8 activation scales of the quantized projections and the checkpoint weights."""

    scales: dict[str, float]
    state: dict

    def quantize_graph(self, graph_path: Path) -> None:
        """Insert FP8 Q/DQ in front of every quantized projection of the exported graph."""
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        model = onnx.load(str(graph_path))
        graph = model.graph
        initializers = {tensor.name: tensor for tensor in graph.initializer}
        zero = helper.make_tensor("fp8_zero_point", TensorProto.FLOAT8E4M3FN, [], [0.0])
        graph.initializer.append(zero)
        done = set()
        nodes = []
        for node in graph.node:
            match = _MATMUL.search(node.name) if node.op_type == "MatMul" else None
            short = None
            if match is not None and match.group("module") in _MODULES:
                short = f"layer.{match.group('layer')}.{_MODULES[match.group('module')]}"
            if short is None or short not in self.scales:
                nodes.append(node)
                continue
            if short in done or node.input[1] not in initializers:
                raise ValueError(f"unexpected UniSpeech-SAT graph at {node.name}")
            done.add(short)
            original = initializers[node.input[1]]
            work_type = helper.tensor_dtype_to_np_dtype(original.data_type)
            weight = np.asarray(self.state[state_name(short)], dtype=np.float32).T
            if tuple(weight.shape) != tuple(original.dims):
                raise ValueError(f"UniSpeech-SAT weight {short} does not match the graph")
            packed, weight_scale = quantize_fp8_weight(weight)
            stored = helper.make_tensor(
                f"{short}.weight_fp8",
                TensorProto.FLOAT8E4M3FN,
                packed.shape,
                packed.tobytes(),
                raw=True,
            )
            graph.initializer.remove(original)
            graph.initializer.extend(
                [
                    stored,
                    numpy_helper.from_array(
                        np.asarray(weight_scale, dtype=work_type), f"{short}.weight_scale"
                    ),
                    numpy_helper.from_array(
                        np.asarray(self.scales[short], dtype=work_type), f"{short}.input_scale"
                    ),
                ]
            )
            activation = node.input[0]
            nodes.extend(
                [
                    helper.make_node(
                        "QuantizeLinear",
                        [activation, f"{short}.input_scale", zero.name],
                        [f"{short}.input_fp8"],
                        name=f"{node.name}/input_quantize",
                        saturate=1,
                    ),
                    helper.make_node(
                        "DequantizeLinear",
                        [f"{short}.input_fp8", f"{short}.input_scale", zero.name],
                        [f"{short}.input_dq"],
                        name=f"{node.name}/input_dequantize",
                    ),
                    helper.make_node(
                        "DequantizeLinear",
                        [stored.name, f"{short}.weight_scale", zero.name],
                        [f"{short}.weight_dq"],
                        name=f"{node.name}/weight_dequantize",
                    ),
                ]
            )
            node.input[0] = f"{short}.input_dq"
            node.input[1] = f"{short}.weight_dq"
            nodes.append(node)
        missing = set(self.scales) - done
        if missing:
            raise ValueError(f"UniSpeech-SAT graph has no projection for {sorted(missing)}")
        del graph.node[:]
        graph.node.extend(nodes)
        onnx.save(model, str(graph_path))


def load_state(model_dir: Path) -> dict:
    """The checkpoint's encoder projection weights as fp32 arrays (the build quantizes them)."""
    import torch

    state = torch.load(
        model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
    )
    return {
        name: value.float().numpy()
        for name, value in state.items()
        if name.startswith("unispeech_sat.encoder.")
    }


def refuse_quantized_checkpoint(model_dir: Path) -> None:
    """FP8 self-quantization reads original weights; a quantized checkpoint is refused."""
    if (model_dir / "hf_quant_config.json").is_file():
        raise ValueError(f"{model_dir} is already quantized (hf_quant_config.json)")
    if "quantization_config" in json.loads((model_dir / "config.json").read_text("utf-8")):
        raise ValueError(f"{model_dir} is already quantized (quantization_config)")


def quant_context(
    state, quantization: str, layers: int = 12, path: Path | None = None
) -> QuantContext:
    """Pair the committed activation scales with this checkpoint."""
    if quantization != "fp8":
        raise NotImplementedError(
            f"unispeech_sat supports quantization fp8 or none, not {quantization}"
        )
    return QuantContext(load_activation_scales(scale_key(state, layers), layers, path), state)
