# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Fuyu decoder, calibrated while the engine is built.

No FP8 checkpoint of Fuyu-8B is published, so ``quantization="fp8"`` quantizes the original
BF16 checkpoint while the engine is built, one projection at a time. Nothing derived from
the weights is stored: FP8 weights and all scales are computed during the build.

FP8 recipe (W8A8, per-tensor scales): the fused query/key/value projection, the attention
output projection and both MLP projections of every decoder layer. Weight scale
``max(amax(W) / 448, 2**-24)``; each Dequantize writes FP32 (faster than BF16 here and it
keeps large GEMM outputs finite), the GEMM output is cast to the type of the unquantized
graph and the bias is added after it. Not quantized: the patch projection, the embedding,
the output head, the layer norms and the QK norms.

Activation scales are static, ``max(|x|) / 448`` per projection input (the ModelOpt max
statistic). The build first compiles a BF16 calibration engine with one extra output per
quantized input, runs it on synthetic pictures with drawn shapes and words and a few
questions (prefill and greedy decode), then builds the FP8 engine. Each FP8 projection::

    activation -> Quantize -> Dequantize(fp32) -> MatMul -> cast -> bias
    FP8 weight -> Dequantize(fp32) -------------^
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest FP8 weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
PROJECTIONS = (
    "self_attn.query_key_value",
    "self_attn.dense",
    "mlp.dense_h_to_4h",
    "mlp.dense_4h_to_h",
)
# Calibration engine context and workload. The pictures are whole patches, so the
# processor neither resizes nor pads them.
CALIBRATION_CAPACITY = 1024
CALIBRATION_NEW_TOKENS = 16
CALIBRATION_GRIDS = ((8, 12), (10, 15), (12, 20), (16, 24), (20, 30), (24, 32))
CALIBRATION_PROMPTS = (
    "Generate a coco-style caption.\n",
    "What is the main object in this image?\n",
    "What is the text in this image?\n",
    "What color is the largest shape?\n",
)
CALIBRATION_WORDS = (
    "stop exit open closed total price menu coffee street north invoice date name 2024 "
    "TOTAL 12.50 cash welcome sale hotel river park station table chart report page"
).split()
CALIBRATION_PICTURES = 24
# Applied to every activation scale; tests and broken-build checks change it.
INPUT_SCALE_MULTIPLIER = 1.0


def projection_names(cfg) -> list[str]:
    """``layers.N.<stem>`` of every projection the recipe quantizes, in layer order."""
    return [f"layers.{layer}.{stem}" for layer in range(cfg.layers) for stem in PROJECTIONS]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight).astype(np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("Fuyu weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


class Observer:
    """Graph hook of the calibration engine: one ``amax.<name>`` output per projection input."""

    def __init__(self, names):
        self.names = list(names)
        self.outputs = []

    def observe(self, graph, name, value):
        if name not in self.names:
            return
        x = graph.cast(value, trt.float32)
        magnitude = graph.net.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        axes = (1 << len(x.shape)) - 1
        peak = graph.net.add_reduce(magnitude, trt.ReduceOperation.MAX, axes, True).get_output(0)
        graph.output(peak, "amax." + name)
        self.outputs.append(name)


@dataclass
class QuantContext:
    """Static input scale of each quantized projection (``layers.N.<stem>``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names in the plan so the FP8 kernels can be inspected."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def quantized(self, name) -> bool:
        return name in self.input_scales

    def _scalar(self, net, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), array).get_output(0)

    def linear(self, net, x, weight, name):
        """``x @ weight.T`` as an FP8 GEMM with FP32 Dequantize layers and output.

        ``x`` may be BF16 or FP32 (the norms, attention and the squared ReLU write FP32);
        its Quantize reads it as is.
        """
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = net.add_dequantize(constant, self._scalar(net, weight_scale), trt.float32).get_output(0)
        a_scale = self._scalar(net, self.input_scales[name])
        q = net.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, trt.float32).get_output(0)
        return net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def calibration_picture(index, rows, columns, patch_size):
    """Deterministic RGB picture of ``rows x columns`` whole patches: gradient, noise, shapes, words."""
    from PIL import Image, ImageDraw, ImageFont

    rng = np.random.default_rng(index)
    height, width = rows * patch_size, columns * patch_size
    start, end = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
    ramp = np.linspace(0.0, 1.0, width)[None, :, None]
    pixels = start * (1 - ramp) + end * ramp + rng.normal(0.0, 12.0, (height, width, 3))
    picture = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(picture)
    for _ in range(int(rng.integers(2, 8))):
        left, top = int(rng.integers(0, width - 1)), int(rng.integers(0, height - 1))
        box = (left, top, int(rng.integers(left + 1, width)), int(rng.integers(top + 1, height)))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        (draw.rectangle if rng.integers(0, 2) else draw.ellipse)(box, fill=color)
    for _ in range(int(rng.integers(1, 6))):
        text = " ".join(rng.choice(CALIBRATION_WORDS, int(rng.integers(1, 4))))
        size = int(rng.integers(14, 72))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        position = (int(rng.integers(0, width // 2)), int(rng.integers(0, height // 2 + 1)))
        draw.text(position, text, fill=color, font=ImageFont.load_default(size=size))
    return np.asarray(picture, dtype=np.uint8)


def patch_values(picture, patch_size):
    """Fuyu patches of a whole-patch picture, as the processor orders and normalizes them."""
    height, width, _ = picture.shape
    rows, columns = height // patch_size, width // patch_size
    unit = picture.astype(np.float64) * (1.0 / 255.0)
    values = ((unit.astype(np.float32) - np.float32(0.5)) / np.float32(0.5)).astype(np.float32)
    patches = values.reshape(rows, patch_size, columns, patch_size, 3).transpose(0, 2, 1, 3, 4)
    return np.ascontiguousarray(patches.reshape(rows * columns, patch_size * patch_size * 3))


def calibration_samples(cfg, encode, newline, answer):
    """``(token ids, patch rows)`` of the calibration prompts, laid out like the runtime.

    ``encode`` maps a prompt to token ids without special tokens.
    """
    samples = []
    for index in range(CALIBRATION_PICTURES):
        rows, columns = CALIBRATION_GRIDS[index % len(CALIBRATION_GRIDS)]
        picture = calibration_picture(index, rows, columns, cfg.patch_size)
        prompt = CALIBRATION_PROMPTS[index % len(CALIBRATION_PROMPTS)]
        ids = []
        for _ in range(rows):
            ids += [cfg.image_id] * columns + [newline]
        ids += [cfg.bos, *encode(prompt), answer]
        if len(ids) + CALIBRATION_NEW_TOKENS > CALIBRATION_CAPACITY:
            raise ValueError("Fuyu calibration prompt exceeds the calibration context")
        samples.append((np.asarray(ids, dtype=np.int32), patch_values(picture, cfg.patch_size)))
    return samples


def run_calibration(plan, cfg, runtime, names, samples):
    """Greedy-run the calibration engine on ``samples``; return ``{name: max(|x|)}``."""
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("Fuyu calibration engine could not be loaded")
    context = engine.create_execution_context()
    capacity, rows = runtime["capacity"], runtime["prefill_rows"]
    heads, width, rotary = cfg.heads, cfg.head_dim, cfg.rotary_width
    device = "cuda"
    cache = torch.zeros(
        (cfg.layers, 2, heads, capacity, width), dtype=torch.bfloat16, device=device
    )
    present = torch.zeros(
        (cfg.layers, 2, heads * rows * width), dtype=torch.bfloat16, device=device
    )
    logits = torch.empty((1, cfg.vocab), dtype=torch.float32, device=device)
    peaks = {name: torch.zeros((1, 1), dtype=torch.float32, device=device) for name in names}
    running = {name: torch.zeros((1, 1), dtype=torch.float32, device=device) for name in names}
    for layer in range(cfg.layers):
        for index, kind in enumerate("kv"):
            context.set_tensor_address(f"cache_{kind}_{layer}", cache[layer, index].data_ptr())
            context.set_tensor_address(f"present_{kind}_{layer}", present[layer, index].data_ptr())
    context.set_tensor_address("logits", logits.data_ptr())
    for name, value in peaks.items():
        context.set_tensor_address("amax." + name, value.data_ptr())
    exponent = torch.arange(0, rotary // 2, dtype=torch.float64, device=device) * 2 / rotary
    frequency = (1.0 / torch.pow(torch.tensor(cfg.theta, dtype=torch.float64), exponent)).float()
    columns = torch.arange(capacity + rows, device=device)
    offsets = torch.arange(rows, device=device)
    stream = torch.cuda.Stream()

    def launch(ids, patches, length):
        count = ids.shape[0]
        is_patch = (ids == cfg.image_id).to(torch.int32)[:, None].contiguous()
        phase = (offsets[:count] + length).float()[:, None] * frequency[None, :]
        cos = torch.cat([phase.cos(), phase.cos()], 1).contiguous()
        sin = torch.cat([phase.sin(), phase.sin()], 1).contiguous()
        visible = columns[None, : capacity + count]
        mask = (visible < length) | (
            (visible >= capacity) & (visible - capacity <= offsets[:count, None])
        )
        mask = mask.to(torch.int32)[None].contiguous()
        inputs = {
            "input_ids": ids,
            "patch_values": patches,
            "is_patch": is_patch,
            "rope_cos": cos,
            "rope_sin": sin,
            "causal_mask": mask,
        }
        for name, value in inputs.items():
            context.set_input_shape(name, tuple(value.shape))
            context.set_tensor_address(name, value.data_ptr())
        torch.cuda.synchronize()
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("Fuyu calibration run failed")
        stream.synchronize()
        cache[:, :, :, length : length + count].copy_(
            present[:, :, : heads * count * width].view(cfg.layers, 2, heads, count, width)
        )
        for name in names:
            torch.maximum(running[name], peaks[name], out=running[name])

    with torch.inference_mode():
        for ids, patches in samples:
            ids = torch.as_tensor(ids, device=device)
            values = torch.zeros(
                (ids.shape[0], cfg.patch_values), dtype=torch.float32, device=device
            )
            values[ids == cfg.image_id] = torch.as_tensor(patches, device=device)
            cache.zero_()
            for start in range(0, ids.shape[0], rows):
                launch(
                    ids[start : start + rows].contiguous(),
                    values[start : start + rows].contiguous(),
                    start,
                )
            length = ids.shape[0]
            blank = torch.zeros((1, cfg.patch_values), dtype=torch.float32, device=device)
            for _ in range(CALIBRATION_NEW_TOKENS):
                token = logits.argmax(-1).to(torch.int32)
                if int(token) == cfg.eos:
                    break
                launch(token.contiguous(), blank, length)
                length += 1
    return {name: float(value.item()) for name, value in running.items()}


def activation_scales(amax, multiplier=None) -> dict[str, float]:
    """``max(|x|) / 448`` of each input; a zero or nonfinite range raises."""
    multiplier = INPUT_SCALE_MULTIPLIER if multiplier is None else multiplier
    scales = {}
    for name, value in amax.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"Fuyu calibration found no usable range for {name}")
        scales[name] = value / FP8_E4M3_MAX * multiplier
    return scales


def calibrated_context(cfg, weights, tokenizer_path, newline, answer, *, verbose=False):
    """Build and run the BF16 calibration engine, then return the FP8 recipe with its scales."""
    import torch
    from tokenizers import Tokenizer

    from .graph import PREFILL_ROWS, build_engine

    names = projection_names(cfg)
    observer = Observer(names)
    plan = build_engine(cfg, weights, CALIBRATION_CAPACITY, verbose=verbose, observer=observer)
    if observer.outputs != names:
        raise RuntimeError("Fuyu calibration engine does not observe every quantized projection")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    samples = calibration_samples(
        cfg, lambda text: tokenizer.encode(text, add_special_tokens=False).ids, newline, answer
    )
    runtime = {
        "capacity": CALIBRATION_CAPACITY,
        "prefill_rows": min(CALIBRATION_CAPACITY, PREFILL_ROWS),
    }
    amax = run_calibration(plan, cfg, runtime, names, samples)
    del plan
    torch.cuda.empty_cache()
    return QuantContext(activation_scales(amax))
