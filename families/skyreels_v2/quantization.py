# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SkyReels V2 FP8 and NVFP4 self-quantization with build-time calibration.

``--quantization fp8`` quantizes the original checkpoint while the denoiser engine is built; no
FP8 checkpoint of SkyReels V2 exists. Nothing computed from the checkpoint is stored in this
repository: the weight scales and the activation scales are both computed on every build.

- Weights: FP8 e4m3 with one scale per output channel, ``max(abs(row)) / 448``.
- Activations: one static per-tensor scale per GEMM input, ``max(abs(input)) / 448`` (the max
  statistic of ModelOpt ``FP8_DEFAULT_CFG``), recorded with forward pre-hooks on the Diffusers
  BF16 ``SkyReelsV2Transformer3DModel`` while the Diffusers pipeline denoises the prompts in
  ``CALIBRATION_PROMPTS`` (UniPC flow shift 8, guidance 6, both guidance halves) at
  ``CALIBRATION_PROFILE``. Calibration needs a CUDA GPU.

Quantized (``RECIPE``): in each of the 40 blocks the self-attention ``to_q``/``to_k``/``to_v``
(one shared input scale) and ``to_out.0``, the cross-attention ``to_q`` and ``to_out.0`` and both
feed-forward projections (320 GEMMs). The cross-attention key and value (512 text rows), the
patch embedding, the condition embedders, the modulation, norms, attention, the output
projection, the text encoder and the VAE keep BF16. Each quantized projection becomes::

    BF16 activation -> Quantize -> Dequantize(BF16) -> MatMul -> + BF16 bias
    FP8 weight -> Dequantize(BF16) -^

TensorRT fuses this into an FP8 GEMM with BF16 output.

A projection whose input scale is above ``OUTLIER_RATIO`` times the median of its kind keeps
BF16. When the feed-forward down projection of a block is not quantized, its up projection is
not quantized either: on TensorRT 11.5 an FP8 up projection and GELU feeding a non-FP8 down
projection can give non-finite outputs.

``--quantization nvfp4`` builds the two feed-forward projections (``NVFP4_RECIPE``) as NVFP4 W4A4
GEMMs and the other projections as in the FP8 build, from the same calibration. Weights: E2M1
values packed two per byte, one e4m3 scale per 16 inputs and one ``weight_scale_2 = amax /
(6 * 448)`` per tensor. Activations: dynamic block-16 FP4 quantization with the static global
scale ``amax / (6 * 448)`` (the FP8 input scale divided by 6). NVFP4 needs a Blackwell GPU.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
E2M1_MAX = 6.0
NVFP4_BLOCK_SIZE = 16
QUANTIZATIONS = ("fp8", "nvfp4")
# An input scale above this multiple of the median of its kind keeps the projection unquantized.
OUTLIER_RATIO = 20.0
# Smallest scale kept, so a scale stays a normal BF16 and FP32 value.
MIN_SCALE = 2.0**-24

# GEMM kinds: block projections (relative to ``blocks.N``) that share one input.
GEMMS = {
    "qkv": ("attn1.to_q", "attn1.to_k", "attn1.to_v"),
    "o1": ("attn1.to_out.0",),
    "q2": ("attn2.to_q",),
    "o2": ("attn2.to_out.0",),
    "fc1": ("ffn.net.0.proj",),
    "fc2": ("ffn.net.2",),
}
# Kinds quantized by ``--quantization fp8``.
RECIPE = ("qkv", "o1", "q2", "o2", "fc1", "fc2")
# Kinds that ``--quantization nvfp4`` builds as NVFP4; the other ``RECIPE`` kinds stay FP8.
NVFP4_RECIPE = ("fc1", "fc2")
# E2M1 magnitudes of codes 0 to 7.
_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# Calibration prompts, written for this calibration (none is a test prompt), one seed each.
CALIBRATION_PROMPTS = (
    "A golden retriever runs through shallow waves on a beach at sunset, slow motion.",
    "Aerial view of a winding mountain road with autumn trees, a white car driving up.",
    "A chef chops green onions on a wooden board in a busy restaurant kitchen.",
    "Close-up of rain drops falling on a puddle in a neon-lit city street at night.",
    "An astronaut floats inside a space station, earth visible through the window.",
    "A small sailboat crosses a calm lake surrounded by snowy mountains, morning fog.",
    "Two children fly a red kite in a green park on a windy day, handheld camera.",
    "A steaming cup of coffee on a cafe table, people walking past the window.",
)
CALIBRATION_SEED = 1000
CALIBRATION_STEPS = 30
CALIBRATION_GUIDANCE = 6.0
CALIBRATION_FLOW_SHIFT = 8.0
# Width, height and frames of the calibration videos.
CALIBRATION_PROFILE = (672, 384, 17)

_RECORDED = {projections[0]: kind for kind, projections in GEMMS.items()}
_KIND = {projection: kind for kind, projections in GEMMS.items() for projection in projections}
_BLOCK = re.compile(r"^blocks\.(\d+)\.(.+)$")


def gemm_kind(prefix: str) -> tuple[int, str] | None:
    """``(block, kind)`` of a block projection prefix such as ``blocks.3.attn1.to_k``."""
    match = _BLOCK.match(prefix)
    if match is None or match.group(2) not in _KIND:
        return None
    return int(match.group(1)), _KIND[match.group(2)]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, np.ndarray]:
    """FP8 e4m3 bytes of ``weight`` (``[out, in]``) and one scale ``amax / 448`` per output row."""
    import ml_dtypes

    values = np.asarray(weight, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("SkyReels V2 FP8 weight must be a finite, non-empty matrix")
    amax = np.abs(values).max(axis=1)
    if (amax <= 0.0).any():
        raise ValueError("SkyReels V2 FP8 weight has an all-zero output channel")
    scales = np.maximum(amax / FP8_E4M3_MAX, MIN_SCALE).astype(np.float32)
    scaled = np.clip(values / scales[:, None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))
    return packed, scales


def quantize_nvfp4_weight(weight) -> tuple[np.ndarray, np.ndarray, float]:
    """NVFP4 bytes of ``weight`` (``[out, in]``).

    Returns the E2M1 codes packed two per byte (first value in the low nibble, ``[out, in / 2]``),
    the e4m3 block-scale bytes (``[out, in / 16]``) and ``weight_scale_2 = amax / (6 * 448)``.
    Values round to the nearest E2M1 value, ties to the even code; an all-zero block gets scale 1.
    """
    import torch

    values = np.asarray(weight, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("SkyReels V2 NVFP4 weight must be a finite, non-empty matrix")
    out_features, in_features = values.shape
    if in_features % NVFP4_BLOCK_SIZE:
        raise ValueError(f"SkyReels V2 NVFP4 needs a multiple of 16 inputs, got {in_features}")
    amax = float(np.abs(values).max())
    if amax <= 0.0:
        raise ValueError("SkyReels V2 NVFP4 weight is all zero")
    weight_scale_2 = float(np.float32(amax) / np.float32(E2M1_MAX * FP8_E4M3_MAX))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blocks = torch.from_numpy(values).to(device).reshape(out_features, -1, NVFP4_BLOCK_SIZE)
    block_scale = (blocks.abs().amax(-1) / E2M1_MAX / weight_scale_2).clamp(max=FP8_E4M3_MAX)
    block_scale = block_scale.to(torch.float8_e4m3fn).float()
    block_scale = torch.where(block_scale == 0, torch.ones_like(block_scale), block_scale)
    scaled = blocks / (block_scale.unsqueeze(-1) * weight_scale_2)
    magnitude = scaled.abs()
    code = torch.zeros(scaled.shape, dtype=torch.uint8, device=device)
    for index in range(len(_E2M1_GRID) - 1):
        midpoint = (_E2M1_GRID[index] + _E2M1_GRID[index + 1]) / 2
        # Ties go to the even code.
        above = magnitude >= midpoint if index % 2 else magnitude > midpoint
        code += above.to(torch.uint8)
    code = (code | ((scaled < 0).to(torch.uint8) << 3)).reshape(out_features, in_features)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).cpu().numpy()
    scales = block_scale.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales), weight_scale_2


@dataclass
class QuantContext:
    """Input scale of each quantized GEMM (``blocks.N.<kind>``) and the kinds built as NVFP4."""

    input_scales: dict[str, float]
    nvfp4: frozenset = frozenset()
    keep_alive: list = field(default_factory=list)

    def quantized(self, prefix: str) -> bool:
        """True when the block projection ``prefix`` runs as an FP8 GEMM."""
        located = gemm_kind(prefix)
        return located is not None and f"blocks.{located[0]}.{located[1]}" in self.input_scales

    def linear(self, graph, tensor, weight, bias, prefix: str):
        """FP8 or NVFP4 ``tensor @ weight.T + bias`` with a BF16 result for projection ``prefix``."""
        import tensorrt as trt

        block, kind = gemm_kind(prefix)
        if kind in self.nvfp4:
            return self._nvfp4_linear(graph, tensor, weight, bias, block, kind)
        net = graph.net
        packed, weight_scales = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        constant = net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        dequantize = net.add_dequantize(constant, graph.constant(weight_scales), trt.bfloat16)
        dequantize.axis = 0
        rhs = dequantize.get_output(0)
        input_scale = graph.constant(np.array([self.input_scales[f"blocks.{block}.{kind}"]]))
        quantized = net.add_quantize(
            graph.cast(tensor, trt.bfloat16), input_scale, trt.DataType.FP8
        ).get_output(0)
        lhs = net.add_dequantize(quantized, input_scale, trt.bfloat16).get_output(0)
        product = graph.matmul(lhs, rhs, transpose=True)
        return graph.add(product, graph.constant(np.asarray(bias).reshape(1, -1), trt.bfloat16))

    def _nvfp4_linear(self, graph, tensor, weight, bias, block, kind):
        import tensorrt as trt

        net = graph.net
        packed, block_scale, weight_scale_2 = quantize_nvfp4_weight(weight)
        self.keep_alive.extend((packed, block_scale))
        out_features, in_features = np.shape(weight)
        values = net.add_constant(
            (out_features, in_features),
            trt.Weights(trt.DataType.FP4, packed.ctypes.data, out_features * in_features),
        ).get_output(0)
        scales = net.add_constant(
            block_scale.shape,
            trt.Weights(trt.DataType.FP8, block_scale.ctypes.data, block_scale.size),
        ).get_output(0)
        weight_scale = net.add_dequantize(
            scales, graph.constant(np.array([weight_scale_2])), trt.float32
        ).get_output(0)
        dequantize = net.add_dequantize(values, weight_scale, trt.float32)
        dequantize.axis = 1
        rhs = graph.cast(dequantize.get_output(0), trt.bfloat16)
        global_scale = graph.constant(
            np.array([self.input_scales[f"blocks.{block}.{kind}"] / E2M1_MAX])
        )
        quantize = net.add_dynamic_quantize(
            graph.cast(tensor, trt.bfloat16),
            1,
            NVFP4_BLOCK_SIZE,
            trt.DataType.FP4,
            trt.DataType.FP8,
        )
        quantize.set_input(1, global_scale)
        input_scale = net.add_dequantize(
            quantize.get_output(1), graph.cast(global_scale, trt.bfloat16), trt.bfloat16
        ).get_output(0)
        lhs = net.add_dequantize(quantize.get_output(0), input_scale, trt.bfloat16)
        lhs.axis = 1
        product = graph.matmul(lhs.get_output(0), rhs, transpose=True)
        return graph.add(product, graph.constant(np.asarray(bias).reshape(1, -1), trt.bfloat16))


def activation_amax(root: Path, prompts=CALIBRATION_PROMPTS, profile=CALIBRATION_PROFILE):
    """Largest input magnitude of each recorded GEMM (``blocks.N.<kind>``) over ``prompts``.

    Runs the Diffusers BF16 pipeline (UMT5 encoder and transformer on the GPU) with the
    family's scheduler settings and records the transformer inputs with forward pre-hooks.
    """
    import torch
    from diffusers import SkyReelsV2Pipeline, UniPCMultistepScheduler
    from transformers import UMT5EncoderModel

    if not torch.cuda.is_available():
        raise RuntimeError("SkyReels V2 FP8 calibration requires a CUDA GPU")
    root = Path(root)
    width, height, frames = profile
    # The encoder-only checkpoint stores shared.weight only; tie it as the E2E reference does.
    text_encoder = UMT5EncoderModel.from_pretrained(
        root / "text_encoder",
        dtype=torch.bfloat16,
        tie_word_embeddings=True,
        local_files_only=True,
    )
    pipe = SkyReelsV2Pipeline.from_pretrained(
        root, text_encoder=text_encoder, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=CALIBRATION_FLOW_SHIFT
    )
    pipe.text_encoder.to("cuda")
    pipe.transformer.to("cuda")
    amax: dict[str, float] = {}
    hooks = []
    for name, module in pipe.transformer.named_modules():
        match = _BLOCK.match(name)
        if match and match.group(2) in _RECORDED:
            key = f"blocks.{match.group(1)}.{_RECORDED[match.group(2)]}"

            def record(_module, args, key=key):
                amax[key] = max(amax.get(key, 0.0), float(args[0].detach().abs().amax()))

            hooks.append(module.register_forward_pre_hook(record))
    try:
        with torch.inference_mode():
            for index, prompt in enumerate(prompts):
                generator = torch.Generator("cuda").manual_seed(CALIBRATION_SEED + index)
                pipe(
                    prompt=prompt,
                    height=height,
                    width=width,
                    num_frames=frames,
                    num_inference_steps=CALIBRATION_STEPS,
                    guidance_scale=CALIBRATION_GUIDANCE,
                    max_sequence_length=512,
                    generator=generator,
                    output_type="latent",
                )
    finally:
        for hook in hooks:
            hook.remove()
        del pipe, text_encoder
        torch.cuda.empty_cache()
    return amax


def input_scales_from_amax(amax: dict[str, float], blocks: int, recipe=RECIPE) -> dict[str, float]:
    """Static FP8 input scales ``amax / 448`` of the ``recipe`` kinds; outliers stay BF16."""
    scales: dict[str, float] = {}
    for kind in recipe:
        if kind not in GEMMS:
            raise ValueError(f"unknown SkyReels V2 GEMM kind {kind!r}")
        values = {f"blocks.{n}.{kind}": amax.get(f"blocks.{n}.{kind}") for n in range(blocks)}
        for name, value in values.items():
            if value is None or not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"SkyReels V2 FP8 calibration found no input range for {name}")
        median = float(np.median(list(values.values())))
        for name, value in values.items():
            if value <= OUTLIER_RATIO * median:
                scales[name] = max(value / FP8_E4M3_MAX, MIN_SCALE)
    for block in range(blocks):
        if f"blocks.{block}.fc2" not in scales:
            scales.pop(f"blocks.{block}.fc1", None)
    return scales


def build_quant_context(
    root: Path, blocks: int, *, amax=None, recipe=RECIPE, nvfp4=()
) -> QuantContext:
    """Calibrate the activation scales of one FP8 build; ``nvfp4`` kinds are built as NVFP4."""
    unknown = set(nvfp4) - set(recipe)
    if unknown:
        raise ValueError(f"SkyReels V2 NVFP4 kinds {sorted(unknown)} are not in the recipe")
    if amax is None:
        amax = activation_amax(root)
    scales = input_scales_from_amax(amax, blocks, recipe)
    if not scales:
        raise RuntimeError("SkyReels V2 FP8 calibration left every projection unquantized")
    return QuantContext(input_scales=scales, nvfp4=frozenset(nvfp4))
