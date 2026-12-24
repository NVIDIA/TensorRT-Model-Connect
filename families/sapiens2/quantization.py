# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sapiens2 FP8 self-quantization of the original checkpoint at build time.

FP8 weights are never stored: the original checkpoint is quantized while the engine is built
(``--precision fp16 --quantization fp8``).

Projections: q/k/v, the attention output projection, gate/up and down of every transformer
layer. The patch embedding, norms, rotary embedding, attention scores, residual stream and the
pose head stay as in the fp16 engine.

W8A8: FP8 e4m3 weights with one scale per output channel, ``amax(row) / 448``, computed from
the checkpoint weight on every build. The static per-tensor activation scale of each GEMM input
was calibrated once offline with ``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max
calibration) and is read from ``fp8_activation_scales.json``, keyed by the model config. A GEMM
whose projections are stored as ``null`` stays fp16; a missing entry is an error. Graph::

    activation -> Quantize -> Dequantize(fp16) -> MatMul -> fp16
    FP8 weight -> Dequantize(fp16, per row) ---^
"""

import json
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
FORMATS = ("fp8",)

# Projections that read the same tensor share one input scale; they are also the scale-file
# names under ``layers.N``.
GEMMS = (
    ("attention.q_proj", "attention.k_proj", "attention.v_proj"),
    ("attention.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)
PROJECTIONS = tuple(projection for gemm in GEMMS for projection in gemm)


def scale_key(config):
    """Key of this model config (Transformers ``Sapiens2Config`` dict) in the scale file."""
    return (
        f"sapiens2-h{config['hidden_size']}-l{config['num_hidden_layers']}"
        f"-i{config['intermediate_size']}-a{config['num_attention_heads']}"
    )


def projection_name(layer, projection):
    """Scale-file name of one projection, ``layers.N.<module>``."""
    return f"layers.{layer}.{projection}"


def graph_name(layer, projection):
    """Name of the projection in the normalized checkpoint and the TensorRT graph."""
    return f"model.model.layer.{layer}.{projection}"


def load_activation_scales(config):
    """The committed activation scales of this model config; raise if it was not calibrated."""
    table = json.loads((Path(__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"sapiens2 has no calibrated FP8 activation scales for {key!r} (available: "
            f"{sorted(table)}); run families/sapiens2/calibrate_fp8_scales.py for this model"
        )
    return table[key]


def graph_input_scales(config, table):
    """Static FP8 input scale of every quantized projection, keyed by its graph name.

    The projections of one GEMM group read the same tensor and share one scale (the largest
    stored value). A group with a ``null`` projection is left out and stays fp16.
    """
    scales = {}
    for layer in range(config["num_hidden_layers"]):
        for gemm in GEMMS:
            names = [projection_name(layer, projection) for projection in gemm]
            missing = [name for name in names if name not in table]
            if missing:
                raise ValueError(
                    f"{missing[0]} has no entry in {ACTIVATION_SCALES_FILENAME}; "
                    "run calibrate_fp8_scales.py"
                )
            values = [table[name] for name in names]
            if any(value is None for value in values):
                continue
            for name, value in zip(names, values):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(f"activation scale of {name} must be finite and positive")
            for projection in gemm:
                scales[graph_name(layer, projection)] = float(max(values))
    if not scales:
        raise RuntimeError("sapiens2 FP8 quantization matched no projection")
    return scales


def quantize_fp8_weight(weight):
    """Raw e4m3 bytes of ``weight / scale`` ``[out, in]`` and ``scale = amax(row) / 448``."""
    import ml_dtypes

    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim != 2 or not weight.size:
        raise ValueError("FP8 weight quantization expects a non-empty [out, in] matrix")
    amax = np.abs(weight).max(axis=1)
    if not np.isfinite(amax).all():
        raise ValueError("weight has a non-finite value")
    # An all-zero row keeps a tiny positive scale; its FP8 values are zero.
    scale = (np.maximum(amax, 1e-12) / FP8_E4M3_MAX).astype(np.float32)
    scaled = np.clip(weight / scale[:, None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))
    return packed, scale
