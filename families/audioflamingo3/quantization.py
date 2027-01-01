# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Audio Flamingo 3 language decoder.

No FP8 or NVFP4 checkpoint of ``nvidia/music-flamingo-hf`` exists, so ``quantization="fp8"`` quantizes the
original BF16 checkpoint while the decoder engine is built, one projection at a time. Nothing derived from the
weights is stored: the FP8 weights and the activation scales are computed on every build.

Recipe (W8A8, per-tensor scales): the q, k, v, o, gate, up and down projections of every decoder layer. The audio
encoder, the projector, the embedding, the language-model head and the norms keep BF16, as every public recipe for
an audio tower inside a language model does.

Weight scale ``amax(W) / 448``. Activation scales are static and calibrated during the build: the BF16
Transformers model answers the calibration requests below (synthesized songs that the code generates, each with
a prompt) greedily on the build GPU, and the largest absolute input of each projection over all steps gives
``amax / 448`` (the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration). A projection whose scale is more
than 20 times the median of its kind keeps BF16. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (+ bias)
    FP8 weight -> Dequantize(bf16) -------------^

The attention is explicit (FP32 scores, softmax and value product), so the FP8 Quantize in front of the attention
output projection builds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
QUANTIZATIONS = ("fp8",)
# A projection whose input scale exceeds this multiple of the median of its kind stays BF16.
OUTLIER_RATIO = 20.0
# Hugging Face stems under ``language_model.model.layers.N.``.
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_LAYERS = "language_model.model.layers"
SAMPLE_RATE = 16000
CALIBRATION_NEW_TOKENS = 64

# Calibration requests: a synthesized song (tempo, key as a MIDI root, a chord progression in scale degrees, the
# partial weights of the chord instrument, drums on or off, length in seconds) and a prompt. They differ from the
# E2E song and prompts.
_MAJOR = (0, 2, 4, 5, 7, 9, 11)
_MINOR = (0, 2, 3, 5, 7, 8, 10)
CALIBRATION_REQUESTS = (
    {
        "bpm": 90,
        "root": 57,
        "scale": "minor",
        "degrees": (0, 5, 2, 6),
        "partials": (1.0, 0.6, 0.3),
        "drums": True,
        "seconds": 20.0,
        "prompt": "What genre is this piece, and which instruments can you hear?",
    },
    {
        "bpm": 140,
        "root": 64,
        "scale": "major",
        "degrees": (0, 3, 4, 0),
        "partials": (1.0, 0.5, 0.33, 0.25, 0.2),
        "drums": True,
        "seconds": 35.0,
        "prompt": "Write a short review of this track for a music blog, covering rhythm, harmony and energy.",
    },
    {
        "bpm": 70,
        "root": 62,
        "scale": "major",
        "degrees": (0, 4, 5, 3),
        "partials": (1.0, 0.2),
        "drums": False,
        "seconds": 15.0,
        "prompt": "Describe the mood of this music and a film scene it would suit.",
    },
    {
        "bpm": 128,
        "root": 53,
        "scale": "minor",
        "degrees": (0, 0, 5, 6),
        "partials": (1.0, 0.5, 0.33, 0.25, 0.2, 0.17),
        "drums": True,
        "seconds": 30.0,
        "prompt": "Is this electronic dance music? Explain the arrangement section by section.",
    },
    {
        "bpm": 100,
        "root": 58,
        "scale": "major",
        "degrees": (0, 5, 3, 4),
        "partials": (1.0, 0.7, 0.1),
        "drums": True,
        "seconds": 8.0,
        "prompt": "Estimate the tempo in BPM.",
    },
    {
        "bpm": 160,
        "root": 66,
        "scale": "minor",
        "degrees": (0, 3, 4, 4),
        "partials": (1.0, 0.4, 0.4, 0.1),
        "drums": True,
        "seconds": 45.0,
        "prompt": "List the chords you hear and the key of the song.",
    },
    {
        "bpm": 84,
        "root": 60,
        "scale": "minor",
        "degrees": (0, 2, 5, 4),
        "partials": (1.0, 0.3, 0.15),
        "drums": False,
        "seconds": 25.0,
        "prompt": "Describe the melody and the playing technique of the lead instrument in detail.",
    },
    {
        "bpm": 112,
        "root": 55,
        "scale": "major",
        "degrees": (0, 4, 3, 4),
        "partials": (1.0, 0.45, 0.3, 0.2),
        "drums": True,
        "seconds": 12.0,
        "prompt": "What decade does this production style remind you of, and why?",
    },
)


def _hz(note: float) -> float:
    return 440.0 * 2.0 ** ((note - 69) / 12.0)


def calibration_song(request: dict, seed: int) -> np.ndarray:
    """``request["seconds"]`` of a synthesized loop (chords, bass, melody, optional drums) as float32 samples at
    16 kHz with a 0.8 peak."""
    count = int(round(request["seconds"] * SAMPLE_RATE))
    out = np.zeros(count, dtype=np.float64)
    rng = np.random.default_rng(seed)
    beat_seconds = 60.0 / request["bpm"]
    scale = _MAJOR if request["scale"] == "major" else _MINOR
    root = request["root"]

    def add(
        start: float, duration: float, frequency: float, amplitude: float, decay: float, partials
    ) -> None:
        first = int(round(start * SAMPLE_RATE))
        last = min(count, first + int(round(duration * SAMPLE_RATE)))
        if first < last:
            t = np.arange(last - first, dtype=np.float64) / SAMPLE_RATE
            envelope = amplitude * np.exp(-decay * t) * np.minimum(1.0, t / 0.005)
            out[first:last] += envelope * sum(
                w * np.sin(2.0 * np.pi * frequency * k * t) for k, w in enumerate(partials, 1)
            )

    def noise(start: float, duration: float, amplitude: float, decay: float, high: bool) -> None:
        first = int(round(start * SAMPLE_RATE))
        last = min(count, first + int(round(duration * SAMPLE_RATE)))
        if first < last:
            t = np.arange(last - first, dtype=np.float64) / SAMPLE_RATE
            burst = rng.standard_normal(last - first + 1)
            burst = np.diff(burst) if high else burst[1:]
            out[first:last] += amplitude * np.exp(-decay * t) * burst

    for beat in range(int(np.ceil(request["seconds"] / beat_seconds))):
        start = beat * beat_seconds
        degree = request["degrees"][(beat // 4) % len(request["degrees"])]
        chord = [
            root + scale[(degree + step) % 7] + 12 * ((degree + step) // 7) for step in (0, 2, 4)
        ]
        for note in chord:
            add(start, beat_seconds, _hz(note), 0.06, 2.5, request["partials"])
        add(start, beat_seconds, _hz(chord[0] - 24), 0.14, 2.0, (1.0, 0.3))
        for half in range(2):
            note = root + 12 + scale[int(rng.integers(0, 7))]
            add(
                start + half * beat_seconds / 2, beat_seconds / 2, _hz(note), 0.07, 4.0, (1.0, 0.25)
            )
        if request["drums"]:
            if beat % 2 == 0:
                first = int(round(start * SAMPLE_RATE))
                last = min(count, first + int(0.2 * SAMPLE_RATE))
                t = np.arange(max(0, last - first), dtype=np.float64) / SAMPLE_RATE
                out[first:last] += (
                    0.5 * np.exp(-18.0 * t) * np.sin(2.0 * np.pi * (110.0 - 150.0 * t) * t)
                )
            else:
                noise(start, 0.15, 0.2, 25.0, high=False)
            for half in range(2):
                noise(start + half * beat_seconds / 2, 0.05, 0.05, 80.0, high=True)
    peak = float(np.max(np.abs(out)))
    return (out * (0.8 / peak)).astype(np.float32)


def projection_names(num_layers: int) -> list[str]:
    """Checkpoint stems of every projection the FP8 recipe covers."""
    return [f"{_LAYERS}.{layer}.{stem}" for layer in range(num_layers) for stem in PROJECTIONS]


_LANGUAGE_PROJECTION = re.compile(
    r"language_model\.(?:model\.)?layers\.(\d+)\.("
    + "|".join(re.escape(stem) for stem in PROJECTIONS)
    + r")$"
)


def language_projections(model) -> dict:
    """The decoder projection modules of a Transformers model, keyed by checkpoint stem (the module path may or
    may not include ``.model.``)."""
    found = {}
    for path, module in model.named_modules():
        match = _LANGUAGE_PROJECTION.search(path)
        if match is not None and "audio_tower" not in path:
            found[f"{_LAYERS}.{match.group(1)}.{match.group(2)}"] = module
    return found


def calibrate_input_amax(model_dir: Path, names: list[str]) -> dict[str, float]:
    """Largest absolute input of each projection while the BF16 model answers the calibration requests."""
    import torch
    from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("audioflamingo3 FP8 calibration needs a CUDA GPU")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16
    )
    model = model.to("cuda").eval()
    modules = language_projections(model)
    missing = [name for name in names if name not in modules]
    if missing:
        raise ValueError(f"audioflamingo3 FP8 calibration: the model has no module {missing[0]}")
    amax = dict.fromkeys(names, 0.0)

    def hook(name):
        def record(module, inputs, output):
            amax[name] = max(amax[name], float(inputs[0].detach().abs().max()))

        return record

    handles = [modules[name].register_forward_hook(hook(name)) for name in names]
    try:
        with torch.inference_mode():
            for index, request in enumerate(CALIBRATION_REQUESTS):
                samples = calibration_song(request, seed=1000 + index)
                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": request["prompt"]},
                            {"type": "audio", "audio": samples},
                        ],
                    }
                ]
                inputs = processor.apply_chat_template(
                    conversation, tokenize=True, add_generation_prompt=True, return_dict=True
                ).to("cuda")
                inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
                model.generate(**inputs, max_new_tokens=CALIBRATION_NEW_TOKENS, do_sample=False)
    finally:
        for handle in handles:
            handle.remove()
        del model
        torch.cuda.empty_cache()
    return amax


def scales_from_amax(amax: dict[str, float]) -> dict[str, float | None]:
    """FP8 input scale ``amax / 448`` per projection; ``None`` keeps an outlier (above 20 times the median of its
    kind) in BF16."""
    scales: dict[str, float | None] = {}
    for name, value in amax.items():
        if not (np.isfinite(value) and value > 0):
            raise ValueError(
                f"audioflamingo3 FP8 calibration found no finite input range for {name}"
            )
        scales[name] = value / FP8_E4M3_MAX
    kinds: dict[str, list[float]] = {}
    for name, scale in scales.items():
        kinds.setdefault(name.rsplit(".", 2)[-2] + "." + name.rsplit(".", 1)[-1], []).append(scale)
    medians = {kind: float(np.median(values)) for kind, values in kinds.items()}
    for name, scale in scales.items():
        if scale > OUTLIER_RATIO * medians[name.rsplit(".", 2)[-2] + "." + name.rsplit(".", 1)[-1]]:
            scales[name] = None
    return scales


def activation_scales(model_dir: Path, num_layers: int) -> dict[str, float | None]:
    """Calibrated FP8 input scales of every covered projection (``None``: kept BF16)."""
    return scales_from_amax(calibrate_input_amax(model_dir, projection_names(num_layers)))


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale ``amax / 448``."""
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(weight, dtype=np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not (np.isfinite(amax) and amax > 0):
        raise ValueError(
            "audioflamingo3: a weight without a finite positive amax cannot be quantized"
        )
    scale = amax / FP8_E4M3_MAX
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 input scale of each quantized projection, keyed by checkpoint stem
    (``language_model.model.layers.N.mlp.up_proj``); a projection without a key keeps BF16."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, settings: trt.IBuilderConfig) -> None:
        """Keep per-layer names in the plan so the FP8 kernels can be inspected."""
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def covers(self, name: str) -> bool:
        return name in self.input_scales

    def _scalar(self, network: trt.INetworkDefinition, value: float) -> trt.ITensor:
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def matmul(
        self, network: trt.INetworkDefinition, x: trt.ITensor, name: str, weight
    ) -> trt.ITensor:
        """``x @ weight.T`` as an FP8 GEMM for the ``[out, in]`` checkpoint ``weight`` of projection ``name``; the
        Dequantize and the product use ``x``'s dtype (BF16)."""
        packed, weight_scale = quantize_fp8_weight(weight)
        packed = packed.reshape((1,) * (len(tuple(x.shape)) - 2) + packed.shape)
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


def checked_scales(scales: dict[str, float | None], num_layers: int) -> dict[str, float]:
    """The finite positive scales of every covered projection; ``None`` entries stay BF16."""
    input_scales = {}
    for name in projection_names(num_layers):
        if name not in scales:
            raise ValueError(f"audioflamingo3 FP8 calibration has no scale for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(
                f"audioflamingo3 activation scale of {name} must be finite and positive"
            )
        input_scales[name] = float(scale)
    return input_scales


def decoder_quantization(model_dir: Path, num_layers: int, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection, calibrated now."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"audioflamingo3 quantization must be none or fp8, not {quantization!r}")
    return QuantContext(checked_scales(activation_scales(model_dir, num_layers), num_layers))
