# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Music Flamingo language decoder.

No ModelOpt FP8 or NVFP4 checkpoint of ``nvidia/music-flamingo-2601-hf`` exists, so
``quantization="fp8"`` quantizes the original BF16 checkpoint while the decoder engine is
built, one projection at a time. Nothing derived from the weights is stored: the FP8
weights and the activation scales are computed on every build.

Recipe (W8A8, per-tensor scales): the q, k, v, o, gate, up and down projections of every
decoder layer. The audio encoder, the projector, the embedding, the language-model head
and the norms keep BF16, as public recipes for an audio tower inside a language model do.

Weight scale ``max(amax(W) / 448, 2**-24)``. Activation scales are static and calibrated
during the build: the BF16 Transformers model answers the calibration requests below
(songs that the code synthesizes, each with an instruction) greedily on the build GPU,
and the largest absolute input of each projection over all steps gives ``amax / 448``
(the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration). A projection whose scale
is more than 20 times the median of its kind keeps BF16. Each quantized projection
becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16) [+ bias in fp32]
    FP8 weight -> Dequantize(bf16) -------------^

The attention is explicit (FP32 scores, softmax and value product), so the FP8 Quantize
in front of the attention output projection builds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
QUANTIZATIONS = ("fp8",)
# A projection whose input scale exceeds this multiple of the median of its kind stays BF16.
OUTLIER_RATIO = 20.0
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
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

# Calibration requests: a song (tempo, key as a MIDI root note, major or minor, a chord
# progression in scale degrees, partial weights of the chord voice, drums, length in
# seconds) and an instruction. They differ from the E2E melody and instructions.
_MAJOR = (0, 2, 4, 5, 7, 9, 11)
_MINOR = (0, 2, 3, 5, 7, 8, 10)
CALIBRATION_REQUESTS = (
    {
        "bpm": 92,
        "root": 57,
        "scale": "minor",
        "degrees": (0, 5, 2, 6),
        "partials": (1.0, 0.6, 0.3),
        "drums": True,
        "seconds": 20.0,
        "prompt": "What genre is this piece, and which instruments can you hear?",
    },
    {
        "bpm": 138,
        "root": 64,
        "scale": "major",
        "degrees": (0, 3, 4, 0),
        "partials": (1.0, 0.5, 0.33, 0.25),
        "drums": True,
        "seconds": 36.0,
        "prompt": "Write a short review of this track for a music blog, covering rhythm, harmony and energy.",
    },
    {
        "bpm": 72,
        "root": 62,
        "scale": "major",
        "degrees": (0, 4, 5, 3),
        "partials": (1.0, 0.2),
        "drums": False,
        "seconds": 15.0,
        "prompt": "Describe the mood of this music and a film scene it would suit.",
    },
    {
        "bpm": 126,
        "root": 53,
        "scale": "minor",
        "degrees": (0, 0, 5, 6),
        "partials": (1.0, 0.5, 0.33, 0.25, 0.2),
        "drums": True,
        "seconds": 30.0,
        "prompt": "Is this electronic dance music? Explain the arrangement section by section.",
    },
    {
        "bpm": 104,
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
    """``request["seconds"]`` of a synthesized loop (chords, bass, melody, optional drums) as
    float32 samples at 16 kHz with a 0.8 peak."""
    count = int(round(request["seconds"] * SAMPLE_RATE))
    out = np.zeros(count, dtype=np.float64)
    rng = np.random.default_rng(seed)
    beat = 60.0 / request["bpm"]
    scale = _MAJOR if request["scale"] == "major" else _MINOR
    root = request["root"]

    def span(start: float, duration: float) -> tuple[int, int]:
        first = int(round(start * SAMPLE_RATE))
        return first, min(count, first + int(round(duration * SAMPLE_RATE)))

    def tone(start, duration, frequency, amplitude, decay, partials) -> None:
        first, last = span(start, duration)
        if first < last:
            t = np.arange(last - first, dtype=np.float64) / SAMPLE_RATE
            envelope = amplitude * np.exp(-decay * t) * np.minimum(1.0, t / 0.005)
            out[first:last] += envelope * sum(
                weight * np.sin(2.0 * np.pi * frequency * k * t)
                for k, weight in enumerate(partials, 1)
            )

    def noise(start, duration, amplitude, decay, bright: bool) -> None:
        first, last = span(start, duration)
        if first < last:
            t = np.arange(last - first, dtype=np.float64) / SAMPLE_RATE
            burst = rng.standard_normal(last - first + 1)
            burst = np.diff(burst) if bright else burst[1:]
            out[first:last] += amplitude * np.exp(-decay * t) * burst

    for index in range(int(np.ceil(request["seconds"] / beat))):
        start = index * beat
        degree = request["degrees"][(index // 4) % len(request["degrees"])]
        chord = [
            root + scale[(degree + step) % 7] + 12 * ((degree + step) // 7) for step in (0, 2, 4)
        ]
        for note in chord:
            tone(start, beat, _hz(note), 0.06, 2.5, request["partials"])
        tone(start, beat, _hz(chord[0] - 24), 0.14, 2.0, (1.0, 0.3))
        for half in range(2):
            note = root + 12 + scale[int(rng.integers(0, 7))]
            tone(start + half * beat / 2, beat / 2, _hz(note), 0.07, 4.0, (1.0, 0.25))
        if request["drums"]:
            if index % 2 == 0:
                first, last = span(start, 0.2)
                t = np.arange(max(0, last - first), dtype=np.float64) / SAMPLE_RATE
                out[first:last] += (
                    0.5 * np.exp(-18.0 * t) * np.sin(2.0 * np.pi * (110.0 - 150.0 * t) * t)
                )
            else:
                noise(start, 0.15, 0.2, 25.0, bright=False)
            for half in range(2):
                noise(start + half * beat / 2, 0.05, 0.05, 80.0, bright=True)
    return (out * (0.8 / float(np.max(np.abs(out))))).astype(np.float32)


def projection_names(num_layers: int) -> list[str]:
    """Checkpoint stems of every projection the FP8 recipe covers."""
    return [f"{_LAYERS}.{layer}.{stem}" for layer in range(num_layers) for stem in PROJECTIONS]


def kind(name: str) -> str:
    """``self_attn.q_proj`` for ``language_model.model.layers.3.self_attn.q_proj``."""
    return name.split(".", 4)[-1]


_LANGUAGE_PROJECTION = re.compile(
    r"language_model\.(?:model\.)?layers\.(\d+)\.("
    + "|".join(re.escape(stem) for stem in PROJECTIONS)
    + r")$"
)


def language_projections(model) -> dict:
    """The decoder projection modules of a Transformers model, keyed by checkpoint stem
    (the module path may or may not include ``.model.``); the audio tower is skipped."""
    found = {}
    for path, module in model.named_modules():
        match = _LANGUAGE_PROJECTION.search(path)
        if match is not None and "audio_tower" not in path:
            found[f"{_LAYERS}.{match.group(1)}.{match.group(2)}"] = module
    return found


def calibrate_input_amax(model_dir: Path, names: list[str]) -> dict[str, float]:
    """Largest absolute input of each projection while the BF16 model answers the
    calibration requests."""
    import torch
    from transformers import AutoProcessor, MusicFlamingoForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("musicflamingo FP8 calibration needs a CUDA GPU")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = (
        MusicFlamingoForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    modules = language_projections(model)
    missing = [name for name in names if name not in modules]
    if missing:
        raise ValueError(f"musicflamingo FP8 calibration: the model has no module {missing[0]}")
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
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": "calibration.wav"},
                            {"type": "text", "text": request["prompt"]},
                        ],
                    }
                ]
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = processor(
                    text=text, audio=[samples], sampling_rate=SAMPLE_RATE, return_tensors="pt"
                ).to("cuda")
                inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
                model.generate(
                    **inputs,
                    max_new_tokens=CALIBRATION_NEW_TOKENS,
                    do_sample=False,
                    repetition_penalty=1.0,
                )
    finally:
        for handle in handles:
            handle.remove()
        del model
        torch.cuda.empty_cache()
    return amax


def scales_from_amax(amax: dict[str, float]) -> dict[str, float | None]:
    """FP8 input scale ``amax / 448`` per projection; ``None`` keeps an outlier (above 20
    times the median of its kind) in BF16."""
    scales: dict[str, float | None] = {}
    for name, value in amax.items():
        if not (np.isfinite(value) and value > 0):
            raise ValueError(
                f"musicflamingo FP8 calibration found no finite input range for {name}"
            )
        scales[name] = value / FP8_E4M3_MAX
    kinds: dict[str, list[float]] = {}
    for name, scale in scales.items():
        kinds.setdefault(kind(name), []).append(scale)
    medians = {stem: float(np.median(values)) for stem, values in kinds.items()}
    return {
        name: None if scale > OUTLIER_RATIO * medians[kind(name)] else scale
        for name, scale in scales.items()
    }


def activation_scales(model_dir: Path, num_layers: int) -> dict[str, float | None]:
    """Calibrated FP8 input scales of every covered projection (``None``: kept BF16)."""
    return scales_from_amax(calibrate_input_amax(model_dir, projection_names(num_layers)))


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight, dtype=np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("musicflamingo weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 input scale of each quantized projection, keyed by checkpoint stem
    (``language_model.model.layers.N.mlp.up_proj``); a projection without a key keeps BF16."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, settings) -> None:
        """Keep per-layer names in the plan and turn the fused gate/up kernel off.

        TensorRT 11.1 fails to compile the fused gate/up (dual GEMM) kernel whose output
        feeds an FP8 Quantize in other families. The route is set only when this TensorRT
        build lists the knob.
        """
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(settings, "all_build_routes", ""):
            settings.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    def _scalar(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def linear(self, graph, x, weight, bias, name: str):
        """``x @ weight.T (+ bias)`` as an FP8 GEMM; the result has the dtype of ``x``."""
        network = graph.network
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(
            constant, self._scalar(network, weight_scale), trt.bfloat16
        ).get_output(0)
        a_scale = self._scalar(network, self.input_scales[name])
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, trt.bfloat16).get_output(0)
        y = graph.matmul(a, w, transpose_b=True)
        if bias is not None:
            y = graph.add(
                graph.cast(y, trt.float32), graph.const(bias.reshape(1, -1), float32=True)
            )
        return graph.cast(y, x.dtype)


def checked_scales(scales: dict[str, float | None], num_layers: int) -> dict[str, float]:
    """The finite positive scales of every covered projection; ``None`` entries stay BF16."""
    input_scales = {}
    for name in projection_names(num_layers):
        if name not in scales:
            raise ValueError(f"musicflamingo FP8 calibration has no scale for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(
                f"musicflamingo activation scale of {name} must be finite and positive"
            )
        input_scales[name] = float(scale)
    return input_scales


def decoder_quantization(model_dir: Path, num_layers: int, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection,
    calibrated now."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"musicflamingo quantization must be none or fp8, not {quantization!r}")
    return QuantContext(checked_scales(activation_scales(model_dir, num_layers), num_layers))
