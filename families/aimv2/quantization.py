# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the AIMv2 vision transformer.

``quantization="fp8"`` quantizes the original checkpoint while the engine is built, because no
FP8 checkpoint of AIMv2 exists. Every scale is computed at build time; no FP8 weight, scale or
amax file is stored in the repository or in a model file.

* Weight scale of each projection: ``max(abs(weight)) / 448`` (448 is the largest finite e4m3
  value). The FP8 bytes are fed to the engine as constants.
* Input (activation) scale of each projection: ``max(abs(input)) / 448`` over a fixed set of
  seeded synthetic images (:func:`calibration_pixels`) that :func:`calibrate_input_amax` runs
  through a float32 PyTorch copy of the vision transformer. The images are smooth random
  color fields with a natural-image spectrum, color blocks and edges, made at the checkpoint
  resolution and normalized with the checkpoint mean and deviation.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -----------------^

Quantized (the public ViT FP8 recipes of ModelOpt and TensorRT): per transformer block the
query, key and value projections (one shared Quantize with the largest of their input scales;
each keeps its own weight scale), the attention output projection, and the gate, up and down
projections of the SwiGLU feed-forward network (gate and up share one Quantize). The three
feed-forward projections are always quantized together. A block whose down-projection input
scale is more than 20 times the median of all blocks (the massive activations of a few AIMv2
blocks; blocks 0, 3, 9 and 23 of the released checkpoint) keeps its feed-forward network in
fp16, because one per-tensor scale that covers those values leaves too few FP8 steps for the
rest; its attention projections stay FP8. The patch convolution, the learned positions, the
RMS normalizations, the attention matmuls, the attention-pooling head, the visual projection
and the L2 normalization are not quantized.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
SUPPORTED = ("fp8",)
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14
ENCODER = "vision_model.encoder.layers"
# Quantized projections of one block, as named below ``vision_model.encoder.layers.N``.
PROJECTIONS = (
    "attention.q_proj",
    "attention.k_proj",
    "attention.v_proj",
    "attention.out_proj",
    "ffn.gate_proj",
    "ffn.up_proj",
    "ffn.down_proj",
)
# A block whose down-projection input scale exceeds this multiple of the median of all blocks
# keeps its feed-forward network unquantized.
OUTLIER_RATIO = 20.0
CALIBRATION_IMAGES = 64
_CALIBRATION_SEED = 20261231


def module_names(layers: int) -> list[str]:
    """Names (without ``.weight``) of every quantized projection of this model config."""
    return [f"{ENCODER}.{layer}.{stem}" for layer in range(layers) for stem in PROJECTIONS]


@dataclass(frozen=True)
class _Projection:
    """FP8 weight bytes ``[out, in]``, weight scale and input scale of one projection."""

    packed: np.ndarray
    weight_scale: float
    input_scale: float


def _scale_const(network, value: float, keep_alive: list):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    keep_alive.append(data)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass(frozen=True)
class QuantContext:
    """Routes the quantized projections through Q/DQ; other projections stay fp16."""

    projections: dict[str, _Projection]
    # trt.Weights holds raw pointers, so every buffer must outlive the engine build.
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        return name in self.projections

    def quantize_input(self, network, activation, names):
        """One Quantize/Dequantize on the input shared by ``names``."""
        scales = [self.projections[name].input_scale for name in names]
        if activation.dtype != trt.float16:
            raise ValueError(f"aimv2 FP8 needs an fp16 activation, got {activation.dtype}")
        scale = _scale_const(network, max(scales), self.keep_alive)
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        return network.add_dequantize(quantized, scale, trt.float16).get_output(0)

    def matmul(self, network, dequantized_activation, name: str):
        """``activation @ weight.T`` for the FP8 weight of ``name`` (fp16 output, no bias)."""
        projection = self.projections[name]
        packed = projection.packed
        self.keep_alive.append(packed)
        rank = len(tuple(dequantized_activation.shape))
        constant = network.add_constant(
            (1,) * (rank - 2) + packed.shape,
            trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size),
        ).get_output(0)
        weight = network.add_dequantize(
            constant, _scale_const(network, projection.weight_scale, self.keep_alive), trt.float16
        ).get_output(0)
        return network.add_matrix_multiply(
            dequantized_activation, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def configure_build(self, settings) -> None:
        """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with ``scale = max(abs(weight)) / 448``.

    Returns the raw fp8 bytes and the scale, which is also the dequantize scale.
    """
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def _smooth_field(rng, size: int, exponent: float) -> np.ndarray:
    """A ``size x size`` random field with amplitude ``1 / f**exponent``, scaled to [0, 1]."""
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.rfftfreq(size)[None, :]
    radius = np.sqrt(fx * fx + fy * fy)
    radius[0, 0] = 1.0
    spectrum = (rng.standard_normal(radius.shape) + 1j * rng.standard_normal(radius.shape)) / (
        radius**exponent
    )
    spectrum[0, 0] = 0.0
    field_ = np.fft.irfft2(spectrum, s=(size, size))
    low, high = np.percentile(field_, (1.0, 99.0))
    return np.clip((field_ - low) / max(high - low, 1e-6), 0.0, 1.0)


def calibration_images(size: int, count: int = CALIBRATION_IMAGES) -> list[np.ndarray]:
    """Seeded synthetic RGB images (``uint8 [size, size, 3]``) of the build-time calibration.

    Each image mixes a smooth random color field with a natural-image spectrum (``1/f``),
    random color blocks with sharp edges, and a fine texture, with a random brightness and
    contrast, so the normalized pixels span the range that real photographs reach.
    """
    rng = np.random.default_rng(_CALIBRATION_SEED)
    images = []
    for _ in range(count):
        base = _smooth_field(rng, size, float(rng.uniform(1.0, 2.0)))
        tint = rng.uniform(0.0, 1.0, (2, 3))
        image = base[..., None] * tint[0] + (1.0 - base[..., None]) * tint[1]
        for channel in range(3):
            image[..., channel] += 0.35 * (_smooth_field(rng, size, 1.5) - 0.5)
        for _ in range(int(rng.integers(0, 6))):
            top, left = rng.integers(0, size, 2)
            height, width = rng.integers(size // 16, size // 2, 2)
            image[top : top + height, left : left + width] = rng.uniform(0.0, 1.0, 3)
        image += float(rng.uniform(0.0, 0.08)) * rng.standard_normal(image.shape)
        image = (image - 0.5) * float(rng.uniform(0.6, 1.4)) + float(rng.uniform(0.35, 0.65))
        images.append(np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8))
    return images


def calibration_pixels(size: int, mean, std, count: int = CALIBRATION_IMAGES) -> np.ndarray:
    """Normalized ``float32 [count, 3, size, size]`` pixels of :func:`calibration_images`."""
    images = np.stack(calibration_images(size, count)).astype(np.float32) / 255.0
    pixels = (images - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(pixels.transpose(0, 3, 1, 2))


def calibrate_input_amax(cfg: dict, weights: dict, pixels: np.ndarray) -> dict[str, float]:
    """Largest absolute input of every quantized projection over ``pixels``.

    Runs the float32 vision transformer of the engine in PyTorch (CUDA when available, TF32
    off), one image at a time.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    width, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    head_dim, patch, eps = width // heads, cfg["patch_size"], cfg["rms_norm_eps"]
    cache = {}

    def tensor(name):
        if name not in cache:
            cache[name] = torch.as_tensor(np.asarray(weights[name], np.float32), device=device)
        return cache[name]

    def linear(x, name):
        bias = tensor(f"{name}.bias") if f"{name}.bias" in weights else None
        return torch.nn.functional.linear(x, tensor(f"{name}.weight"), bias)

    def rms(x, name):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * tensor(f"{name}.weight")

    amax = dict.fromkeys(module_names(cfg["num_hidden_layers"]), 0.0)

    def record(names, x):
        value = float(x.abs().max())
        for name in names:
            amax[name] = max(amax[name], value)

    allow_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.inference_mode():
            for image in pixels:
                x = torch.nn.functional.conv2d(
                    torch.as_tensor(image[None], device=device),
                    tensor("vision_model.embeddings.patch_embed.weight"),
                    tensor("vision_model.embeddings.patch_embed.bias"),
                    stride=patch,
                )
                x = rms(x.flatten(2).transpose(1, 2)[0], "vision_model.embeddings.rms_norm")
                x = x + tensor("vision_model.embeddings.position_embedding.weight")
                for layer in range(cfg["num_hidden_layers"]):
                    prefix = f"{ENCODER}.{layer}"
                    source = rms(x, f"{prefix}.rms_norm1")
                    record([f"{prefix}.attention.{n}_proj" for n in ("q", "k", "v")], source)
                    q, k, v = (
                        linear(source, f"{prefix}.attention.{n}_proj")
                        .view(-1, heads, head_dim)
                        .transpose(0, 1)
                        for n in ("q", "k", "v")
                    )
                    scores = (q * head_dim**-0.5) @ k.transpose(1, 2)
                    context = (scores.softmax(-1) @ v).transpose(0, 1).reshape(-1, width)
                    record([f"{prefix}.attention.out_proj"], context)
                    x = x + linear(context, f"{prefix}.attention.out_proj")
                    source = rms(x, f"{prefix}.rms_norm2")
                    record([f"{prefix}.ffn.gate_proj", f"{prefix}.ffn.up_proj"], source)
                    inner = torch.nn.functional.silu(linear(source, f"{prefix}.ffn.gate_proj"))
                    inner = inner * linear(source, f"{prefix}.ffn.up_proj")
                    record([f"{prefix}.ffn.down_proj"], inner)
                    x = x + linear(inner, f"{prefix}.ffn.down_proj")
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = allow_tf32
    return amax


def refuse_quantized_checkpoint(tensor_names) -> None:
    """Raise when the checkpoint is already quantized (scale tensors)."""
    if any(str(name).endswith((".weight_scale", ".input_scale")) for name in tensor_names):
        raise ValueError(
            "the aimv2 checkpoint is already quantized; FP8 self-quantization needs the original"
        )


def outlier_blocks(amax: dict[str, float], layers: int) -> list[int]:
    """Blocks whose down-projection input amax exceeds ``OUTLIER_RATIO`` x the median."""
    down = [amax[f"{ENCODER}.{layer}.ffn.down_proj"] for layer in range(layers)]
    limit = OUTLIER_RATIO * float(np.median(down))
    return [layer for layer, value in enumerate(down) if value > limit]


def build_quant_context(
    cfg: dict, runtime: dict, weights: dict, quantization: str, *, input_scale_multiplier=1.0
) -> QuantContext:
    """Quantize the projection weights and calibrate their input scales at build time.

    ``input_scale_multiplier`` only exists for tests that check a mis-scaled build is detected.
    """
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"aimv2 supports quantization {list(SUPPORTED)} or none; got {quantization!r}"
        )
    refuse_quantized_checkpoint(weights)
    names = module_names(cfg["num_hidden_layers"])
    missing = [name for name in names if f"{name}.weight" not in weights]
    if missing:
        raise ValueError(f"aimv2 checkpoint has no weight for {missing[:3]}")
    pixels = calibration_pixels(cfg["image_size"], runtime["image_mean"], runtime["image_std"])
    amax = calibrate_input_amax(cfg, weights, pixels)
    skipped = outlier_blocks(amax, cfg["num_hidden_layers"])
    projections = {}
    for name in names:
        if ".ffn." in name and int(name.split(".")[3]) in skipped:
            continue
        input_scale = amax[name] / FP8_E4M3_MAX * input_scale_multiplier
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"calibration gave no finite positive input scale for {name}")
        packed, weight_scale = quantize_fp8_weight(weights[f"{name}.weight"])
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        projections[name] = _Projection(packed, weight_scale, input_scale)
    return QuantContext(projections)
