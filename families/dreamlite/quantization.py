# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DreamLite FP8 self-quantization of the UNet feed-forward products, calibrated at build time.

No FP8 checkpoint of DreamLite exists, so ``quantization="fp8"`` (with precision fp16)
quantizes the original UNet weights while the denoiser plan is built: ``weight scale =
max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3 value), rounded to fp16
because the Dequantize layers run in fp16. FP8 weights are never stored.

The input scales are computed during the same build: the fp16 Diffusers pipeline runs the
``CALIBRATION_PROMPTS`` below (512x512, 30 steps, guidance 3.5, fixed seeds) on the build GPU,
and the input scale of each projection is ``max(abs(input)) / 448`` over every step and both
guidance branches. No scale file is stored, and users run no extra tool.

The denoiser is exported through ONNX, so the quantized products are rewritten in the parsed
TensorRT network: the fp16 activation of each named ``MatMul`` goes through ``Quantize ->
Dequantize`` with its static scale, and its fp16 weight constant is replaced by ``FP8 weight
-> Dequantize``. The bias and everything else stay fp16.

Recipe: both feed-forward products (``ff.net.0.proj`` and ``ff.net.2``) of every transformer
block in the UNet down blocks. The two products of a block are quantized together (an FP8
first product with GELU feeding an fp16 second product gives NaN on TensorRT 11.5). The mid and
up blocks (their feed-forward products more than double the image error), attention, the
convolutions, the text backbone and the decoder stay fp16. A projection without a calibrated
scale or without a product in the network raises: there is no silent fallback.
"""

from __future__ import annotations

import re

import numpy as np

FP8_E4M3_MAX = 448.0
# Smallest scale: an all-zero tensor would otherwise get scale 0 and NaN on 0/0.
SCALE_FLOOR = 2.0**-24
PROJECTIONS = ("ff.net.0.proj", "ff.net.2")
CALIBRATION_PROMPTS = (
    "A small wooden cabin in a snowy pine forest at dusk.",
    "Portrait of an elderly fisherman with a weathered face, natural light.",
    "A plate of colorful macarons on a marble counter.",
    "A vintage red bicycle leaning against a brick wall covered in ivy.",
    "Aerial view of a winding river through autumn hills.",
    "A cat wearing a tiny wizard hat, reading a book, illustration.",
    "A bustling night market with lanterns and food stalls.",
    "A minimalist living room with a large window and a green plant.",
)
CALIBRATION_SEED = 1000
CALIBRATION_STEPS = 30
CALIBRATION_GUIDANCE = 3.5
_MODULE = re.compile(
    r"^down_blocks\.\d+\.attentions\.\d+\.transformer_blocks\.\d+\.ff\.net\.(0\.proj|2)$"
)
# ONNX node names of the exported denoiser, e.g.
# /model/down_blocks.2/attentions.1/transformer_blocks.3/ff/net.0/proj/MatMul.
_NODE = re.compile(
    r"^/model/(down_blocks\.\d+/attentions\.\d+/transformer_blocks\.\d+/ff/net\.(?:0/proj|2))"
    r"/MatMul$"
)


def _fp16(value: float) -> float:
    return float(np.float32(np.float16(np.float32(value))))


def scale_of(amax: float) -> float:
    """fp16-exact per-tensor scale for a tensor whose largest magnitude is ``amax``."""
    if not np.isfinite(amax):
        raise ValueError("tensor has no finite amax to scale from")
    return _fp16(max(amax / FP8_E4M3_MAX, SCALE_FLOOR))


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 bytes with one fp16-exact per-tensor scale."""
    import ml_dtypes

    weight = np.asarray(weight, dtype=np.float32)
    scale = scale_of(float(np.abs(weight).max()))
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def projections(unet) -> list[str]:
    """Module names of every projection the recipe covers."""
    names = [name for name, _ in unet.named_modules() if _MODULE.match(name)]
    if not names or len(names) % len(PROJECTIONS):
        raise ValueError("dreamlite FP8 found no complete down-block feed-forward pairs")
    return names


def record_maxima(model, names):
    """Hook each named module and keep the largest absolute input it sees."""
    modules = dict(model.named_modules())
    maxima = {}
    handles = []
    for name in names:

        def hook(_module, inputs, name=name):
            value = float(inputs[0].detach().abs().amax())
            maxima[name] = max(maxima.get(name, 0.0), value)

        handles.append(modules[name].register_forward_pre_hook(hook))
    return maxima, handles


def calibrate(pipeline, names) -> dict[str, float]:
    """Run the calibration prompts through the pipeline on the GPU; return input scales."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("dreamlite FP8 calibration needs a CUDA GPU")
    maxima, handles = record_maxima(pipeline.unet, names)
    pipeline.to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    try:
        with torch.inference_mode():
            for index, prompt in enumerate(CALIBRATION_PROMPTS):
                pipeline(
                    prompt,
                    height=512,
                    width=512,
                    num_inference_steps=CALIBRATION_STEPS,
                    guidance_scale=CALIBRATION_GUIDANCE,
                    generator=torch.Generator("cpu").manual_seed(CALIBRATION_SEED + index),
                    max_sequence_length=200,
                    output_type="latent",
                )
    finally:
        for handle in handles:
            handle.remove()
        pipeline.to("cpu")
        torch.cuda.empty_cache()
    missing = sorted(set(names) - set(maxima))
    if missing:
        raise RuntimeError(f"dreamlite FP8 calibration saw no input for {missing[:3]}")
    return {name: scale_of(maxima[name]) for name in names}


class Fp8Rewrite:
    """Network rewrite that turns the recipe's denoiser products into FP8 products."""

    def __init__(self, unet, scales: dict[str, float]):
        if any(name.endswith(("weight_scale", "input_scale")) for name, _ in unet.named_buffers()):
            raise ValueError(
                "the dreamlite checkpoint is already quantized; fp8 self-quantization "
                "needs the original checkpoint"
            )
        for name, value in scales.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"FP8 input scale of {name!r} must be finite and positive")
        modules = dict(unet.named_modules())
        self.scales = dict(scales)
        self.weights = {name: modules[name].weight for name in self.scales}
        self.keep_alive = []
        self.quantized = []

    def __call__(self, network) -> None:
        import tensorrt as trt

        for index in range(network.num_layers):
            layer = network.get_layer(index)
            match = _NODE.match(layer.name)
            if layer.type != trt.LayerType.MATRIX_MULTIPLY or not match:
                continue
            name = match.group(1).replace("/", ".")
            if name in self.scales:
                layer.__class__ = trt.IMatrixMultiplyLayer
                self._quantize(network, layer, name)
        missing = sorted(set(self.scales) - set(self.quantized))
        if missing:
            raise RuntimeError(
                f"dreamlite FP8 found no denoiser product for {len(missing)} projections "
                f"(first: {missing[:3]})"
            )

    def _quantize(self, network, layer, name: str) -> None:
        import tensorrt as trt

        activation = layer.get_input(0)
        if activation.dtype != trt.float16:
            raise ValueError(f"dreamlite FP8 needs fp16 activations, got {activation.dtype}")
        weight = self.weights[name].detach().float().cpu().numpy()
        out_features, in_features = weight.shape
        rank = len(layer.get_input(1).shape)
        # Linear exports as activation @ weight.T; keep the checkpoint layout and transpose
        # inside the product instead.
        if tuple(layer.get_input(1).shape)[-2:] != (in_features, out_features):
            raise ValueError(f"unexpected weight layout of {name} in the exported denoiser")
        packed, weight_scale = quantize_fp8_weight(weight)
        packed = packed.reshape((1,) * (rank - 2) + (out_features, in_features))
        self.keep_alive.append(packed)
        w = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(w, self._scale(network, weight_scale), trt.float16)
        scale = self._scale(network, self.scales[name])
        a = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(a, scale, trt.float16)
        layer.set_input(0, a.get_output(0))
        layer.set_input(1, w.get_output(0))
        layer.op1 = trt.MatrixOperation.TRANSPOSE
        self.quantized.append(name)

    def _scale(self, network, value: float):
        import tensorrt as trt

        data = np.asarray([value], dtype=np.float16)
        self.keep_alive.append(data)
        return network.add_constant((1,), trt.Weights(trt.float16, data.ctypes.data, 1)).get_output(
            0
        )
