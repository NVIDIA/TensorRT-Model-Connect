# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SeamlessM4T-owned FP8 self-quantization of the text encoder and text decoder.

No ModelOpt FP8 or NVFP4 checkpoint of SeamlessM4T exists, so ``quantization="fp8"``
quantizes the original FP32 checkpoint while the engines are built, one projection at a
time. Nothing derived from the weights is stored: FP8 weights and activation scales are
computed on every build.

Recipe (W8A8, per-tensor scales): every linear projection of the 12 text encoder layers
(self-attention q, k, v, out; ffn fc1, fc2) and of the 12 text decoder layers (the same plus
cross-attention q, k, v, out). The token embedding, the sinusoidal positions, the tied
language-model head, the layer norms and the attention core keep the build precision (FP16 by
default, FP32 with ``precision="fp32"``).

Weight scale ``amax(W) / 448``. Projections that read one input (self-attention q, k and v;
cross-attention k and v) share one weight scale, the largest amax of the group.

Activation scales are static and calibrated during the build: the FP32 Hugging Face model
translates the source sentences of ``fp8_calibration.json`` greedily, and the largest absolute
input of each projection over all steps gives ``amax / 448`` (the statistic of ModelOpt
``FP8_DEFAULT_CFG`` max calibration). A projection whose scale is more than 20 times the median
of its kind keeps the build precision; the published checkpoint has none. Each quantized
projection becomes::

    activation -> Quantize -> Dequantize(build dtype) -> MatMul (+ bias)
    FP8 weight -> Dequantize(build dtype) ----------------^

The attention is explicit (scores, softmax, matmul in the build dtype), so the FP8 Quantize in
front of the attention output projections builds. Both FFN GEMMs are quantized together.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
QUANTIZATIONS = ("fp8",)
CALIBRATION_FILENAME = "fp8_calibration.json"
# A projection whose input scale exceeds this multiple of the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0
ENCODER_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "ffn.fc1",
    "ffn.fc2",
)
DECODER_PROJECTIONS = (
    *ENCODER_PROJECTIONS[:4],
    "cross_attention.q_proj",
    "cross_attention.k_proj",
    "cross_attention.v_proj",
    "cross_attention.out_proj",
    *ENCODER_PROJECTIONS[4:],
)
# Projections that read the same input and therefore share one weight scale.
SHARED_INPUT = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("cross_attention.k_proj", "cross_attention.v_proj"),
)
_QUANTIZED_WEIGHT = re.compile(r"\.(weight_scale|input_scale|weight_scale_2)$")


def projection_names(cfg) -> list[str]:
    """Checkpoint stems of every projection the FP8 recipe covers."""
    names = []
    for prefix, stems, layers in (
        ("text_encoder", ENCODER_PROJECTIONS, cfg["encoder_layers"]),
        ("text_decoder", DECODER_PROJECTIONS, cfg["decoder_layers"]),
    ):
        for layer in range(int(layers)):
            names += [f"{prefix}.layers.{layer}.{stem}" for stem in stems]
    return names


def reject_quantized_checkpoint(cfg, weight_names) -> None:
    """Self-quantization starts from the original weights; refuse an already quantized checkpoint."""
    if cfg.get("quantization_config") or any(_QUANTIZED_WEIGHT.search(n) for n in weight_names):
        raise ValueError(
            "SeamlessM4T FP8 quantizes the original checkpoint while building; "
            "this checkpoint is already quantized"
        )


def calibration_samples() -> tuple[list[dict], int]:
    """The committed calibration source sentences and the greedy output length."""
    data = json.loads((Path(__file__).parent / CALIBRATION_FILENAME).read_text(encoding="utf-8"))
    return data["samples"], int(data["max_new_tokens"])


def calibrate_input_amax(root, names) -> dict[str, float]:
    """Largest absolute input of each projection while the FP32 model translates the samples."""
    import torch
    from transformers import AutoTokenizer, SeamlessM4TForTextToText

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SeamlessM4TForTextToText.from_pretrained(
        root, dtype=torch.float32, local_files_only=True, attn_implementation="eager"
    )
    model = model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    targets = model.generation_config.text_decoder_lang_to_code_id
    modules = dict(model.named_modules())
    amax = dict.fromkeys(names, 0.0)

    def hook(name):
        def record(module, inputs, output):
            amax[name] = max(amax[name], float(inputs[0].detach().abs().max()))

        return record

    handles = [modules[name].register_forward_hook(hook(name)) for name in names]
    samples, max_new_tokens = calibration_samples()
    try:
        with torch.inference_mode():
            for sample in samples:
                tag = tokenizer.convert_tokens_to_ids(f"__{sample['source']}__")
                if tag == tokenizer.unk_token_id or sample["target"] not in targets:
                    raise ValueError(f"SeamlessM4T calibration sample languages {sample} unknown")
                tokenizer.src_lang = sample["source"]
                inputs = tokenizer(sample["text"], return_tensors="pt").to(device)
                model.generate(
                    **inputs,
                    tgt_lang=sample["target"],
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                )
    finally:
        for handle in handles:
            handle.remove()
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return amax


def activation_scales(root, cfg) -> dict[str, float | None]:
    """FP8 input scale ``amax / 448`` per projection; ``None`` keeps an outlier unquantized."""
    names = projection_names(cfg)
    amax = calibrate_input_amax(root, names)
    scales = {}
    for name in names:
        if not (np.isfinite(amax[name]) and amax[name] > 0):
            raise ValueError(f"SeamlessM4T FP8 calibration found no finite input range for {name}")
        scales[name] = amax[name] / FP8_E4M3_MAX
    kinds = {}
    for name, scale in scales.items():
        kinds.setdefault((name.split(".", 1)[0], name.split(".", 3)[3]), []).append(scale)
    medians = {kind: float(np.median(values)) for kind, values in kinds.items()}
    for name, scale in scales.items():
        if scale > OUTLIER_RATIO * medians[(name.split(".", 1)[0], name.split(".", 3)[3])]:
            scales[name] = None
    return scales


def quantize_fp8_weight(weight, amax: float | None = None) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale ``amax / 448``."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight)).float()
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    if amax is None:
        amax = float(tensor.abs().max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


def _scalar(network, value: float, keep_alive: list):
    array = np.asarray([value], dtype=np.float32)
    keep_alive.append(array)
    return network.add_constant((1,), array).get_output(0)


@dataclass
class QuantContext:
    """Static FP8 input scale (and shared weight amax) of each quantized projection.

    Keys are checkpoint weight stems, ``text_decoder.layers.N.ffn.fc1``; a projection without
    a key (and the language-model head) keeps the build precision.
    """

    input_scales: dict[str, float]
    weight_amax: dict[str, float] = field(default_factory=dict)
    keep_alive: list = field(default_factory=list)

    def configure(self, trt_config) -> None:
        """Keep per-layer names in the plan so the FP8 kernels can be inspected."""
        trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def covers(self, key: str) -> bool:
        return key in self.input_scales

    def matmul(self, network, value, key: str, weight):
        """``value @ weight.T`` for the ``[out, in]`` FP32 ``weight`` of projection ``key``.

        The Dequantize and the product use ``value``'s dtype (the build precision).
        """
        packed, weight_scale = quantize_fp8_weight(weight, self.weight_amax.get(key))
        shape = (1,) * (len(value.shape) - 2) + packed.shape
        # trt.Weights and constants keep raw pointers: the buffers must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(
            constant, _scalar(network, weight_scale, self.keep_alive), value.dtype
        ).get_output(0)
        a_scale = _scalar(network, self.input_scales[key], self.keep_alive)
        q = network.add_quantize(value, a_scale, trt.DataType.FP8).get_output(0)
        x = network.add_dequantize(q, a_scale, value.dtype).get_output(0)
        return network.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def fp8_quantization(root, cfg, weights, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one calibrated activation scale per projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"SeamlessM4T quantization must be none or fp8, not {quantization!r}")
    scales = activation_scales(root, cfg)
    input_scales = {}
    for name in projection_names(cfg):
        scale = scales.get(name)
        if scale is None:
            continue
        if isinstance(scale, bool) or not (np.isfinite(scale) and scale > 0):
            raise ValueError(f"SeamlessM4T activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    weight_amax = {}
    for name in projection_names(cfg):
        stem = name.split(".", 3)[3]
        for group in SHARED_INPUT:
            if stem != group[0]:
                continue
            base = name[: -len(stem)]
            names = [base + member for member in group]
            if all(member in input_scales for member in names):
                amax = max(float(np.abs(weights[member + ".weight"]).max()) for member in names)
                weight_amax.update(dict.fromkeys(names, amax))
    return QuantContext(input_scales, weight_amax)
