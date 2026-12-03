# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EmbeddingGemma2-owned FP8 self-quantization and TensorRT Q/DQ projections.

No FP8 checkpoint of this model exists, so the original BF16 checkpoint is used as is.
Weights are quantized at build time, one projection at a time: ``scale = max(abs(weight)) /
448`` (448 is the largest finite e4m3 value), and the FP8 bytes are fed to the engine as a
constant. The activation scale of each projection input needs real data, so it was calibrated
once offline with ``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``) and is read from
``fp8_activation_scales.json``. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize -> MatMul
    FP8 weight -> Dequantize -----------------^

Both Dequantize layers output the activation type, so the GEMM writes it directly. Weights keep
the checkpoint's ``[out_features, in_features]`` layout and the matmul transposes them.
"""

import json
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Projection stems of each text layer that are quantized. The embedding table, the per-layer
# input projections (``ple``), norms and the final ``embedding_projection`` stay in the build
# precision.
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def projection_names(config):
    """Names (weight keys without ``.weight``) of every projection the recipe quantizes."""
    return [
        f"layers.{index}.{stem}"
        for index in range(config.num_hidden_layers)
        for stem in PROJECTIONS
    ]


def _abs_sum(array):
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(config, weights):
    """Key of this model's entry in the activation-scale file.

    The key holds the model config values that set the projection sizes, plus two numeric
    weight sums (sum of absolute values, 5 significant digits) of the first query projection
    and of the final embedding projection, which tell apart checkpoints of the same config.
    """
    return (
        f"embedding_gemma2-h{config.hidden_size}-l{config.num_hidden_layers}"
        f"-i{config.intermediate_size}-v{config.vocab_size}-e{config.embedding_dim}"
        f"-w{_abs_sum(weights['layers.0.self_attn.q_proj.weight']):.4e}"
        f"-{_abs_sum(weights['embedding_projection.weight']):.4e}"
    )


def quantize_fp8_weight(weight):
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(abs(weight)) / 448``; the same scale is the
    dequantize scale in the engine.
    """
    import ml_dtypes

    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def load_activation_scales(config, weights, path=None):
    """Return the committed activation scales for this checkpoint, or raise when none exist.

    An entry of ``None`` marks a projection that the calibration left unquantized on purpose
    (an outlier scale). Every projection of the recipe must have an entry.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME if path is None else Path(path)
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"EmbeddingGemma2 FP8 build requires {path}") from error
    key = scale_key(config, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/embeddinggemma2/calibrate_fp8_scales.py for this checkpoint."
        )
    scales = table[key]
    expected = set(projection_names(config))
    if set(scales) != expected:
        raise ValueError(
            f"EmbeddingGemma2 FP8 scales for {key!r} do not match the recipe: missing "
            f"{sorted(expected - set(scales))}, unexpected {sorted(set(scales) - expected)}"
        )
    for name, value in scales.items():
        if value is not None and not (isinstance(value, (int, float)) and 0 < value < np.inf):
            raise ValueError(f"EmbeddingGemma2 FP8 scale of {name} must be positive or null")
    return scales


class FP8Context:
    """Routes the projections that have a scale through FP8 Q/DQ; others stay unquantized."""

    def __init__(self, input_scales):
        self.input_scales = {name: float(v) for name, v in input_scales.items() if v is not None}
        if not self.input_scales:
            raise ValueError("EmbeddingGemma2 FP8 build has no projection to quantize")
        # trt.Weights holds a raw pointer, so the FP8 bytes must outlive the build.
        self.keep_alive = []

    def covers(self, name):
        """Return True when the projection ``name`` is quantized."""
        return name in self.input_scales

    def linear(self, network, tensor, weight, name):
        """Add ``tensor @ weight.T`` as an FP8 GEMM with a static activation scale."""
        import tensorrt as trt

        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        out_features, in_features = packed.shape
        constant = network.add_constant(
            (out_features, in_features),
            trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size),
        ).get_output(0)
        weight_dq = network.add_dequantize(
            constant, _scale(network, weight_scale), tensor.dtype
        ).get_output(0)
        activation_scale = _scale(network, self.input_scales[name])
        quantized = network.add_quantize(tensor, activation_scale, trt.DataType.FP8).get_output(0)
        activation_dq = network.add_dequantize(
            quantized, activation_scale, tensor.dtype
        ).get_output(0)
        return network.add_matrix_multiply(
            activation_dq, trt.MatrixOperation.NONE, weight_dq, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def _scale(network, value):
    return network.add_constant((1,), np.asarray([value], dtype=np.float32)).get_output(0)


def is_quantized_checkpoint(raw_config, tensor_names):
    """Return True when the checkpoint already holds quantized weights or scales."""
    if raw_config.get("quantization_config") or (raw_config.get("text_config") or {}).get(
        "quantization_config"
    ):
        return True
    return any(
        name.endswith((".weight_scale", ".input_scale", ".weight_scale_2")) for name in tensor_names
    )


def create_context(raw_config, config, weights, tensor_names):
    """Build the FP8 context for an original BF16 checkpoint, refusing a quantized one."""
    if is_quantized_checkpoint(raw_config, tensor_names):
        raise ValueError(
            "EmbeddingGemma2 quantization=fp8 quantizes the original BF16 checkpoint; "
            "this checkpoint is already quantized"
        )
    return FP8Context(load_activation_scales(config, weights))
