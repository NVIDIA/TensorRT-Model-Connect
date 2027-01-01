# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 self-quantization of the d1 decoder, calibrated at build time.

The BF16 checkpoint is used as is; no FP8 weight or scale file is stored or downloaded.
At build time:

1. Every quantized projection's input range is measured on the fixed calibration records below
   (text, JSON and synthetic images, run through upstream ``Lfm2VlForConditionalGeneration`` with
   ``trust_remote_code=False`` on the GPU), one decision prompt per question, as the runtime runs
   them. The activation scale is ``max(abs(input)) / 448``.
2. Each weight gets ``max(abs(weight)) / 448`` and is rounded to FP8 e4m3 on the host.

Both scales are rounded up to a BF16 value, so the BF16 Quantize and the Dequantize see the same
number. A projection becomes::

    activation (BF16) -> Quantize -> Dequantize -> MatMul -> BF16
    FP8 weight ------------------> Dequantize ---^

Quantized: the conv blocks' ``in_proj`` and ``out_proj``, the attention ``q_proj``, ``k_proj`` and
``v_proj`` and the SwiGLU ``w1``, ``w3`` and ``w2`` of every decoder layer. Not quantized: the
vision tower and the projector, the depthwise short convolution, the attention output projection,
the embedding (tied with the output head), and the norms.
"""

import math

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
TEXT = "model.language_model."
CONV_PROJECTIONS = ("conv.in_proj", "conv.out_proj")
ATTENTION_PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
FFN_PROJECTIONS = ("feed_forward.w1", "feed_forward.w3", "feed_forward.w2")
# Dequantize and GEMM type of the quantized projections.
DEQUANTIZE_TYPE = trt.bfloat16


def projection_names(text) -> list[str]:
    """Checkpoint names (without ``.weight``) of the projections the FP8 build quantizes."""
    names = []
    for index, kind in enumerate(text["layer_types"]):
        p = f"{TEXT}layers.{index}."
        mixer = CONV_PROJECTIONS if kind == "conv" else ATTENTION_PROJECTIONS
        names += [p + stem for stem in mixer + FFN_PROJECTIONS]
    return names


def bf16_ceil(value: float) -> float:
    """The smallest BF16 value at or above a positive finite FP32 value."""
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"FP8 scale must be positive and finite, got {value}")
    bits = int(np.asarray(value, dtype=np.float32).view(np.uint32))
    if bits & 0xFFFF:
        bits = (bits | 0xFFFF) + 1
    rounded = float(np.asarray(bits & 0xFFFF0000, dtype=np.uint32).view(np.float32))
    if not math.isfinite(rounded):
        raise ValueError(f"FP8 scale {value} has no finite BF16 value at or above it")
    return rounded


def quantize_fp8_weight(weight):
    """A BF16 ``[out, in]`` torch weight as raw FP8 e4m3 bytes and its BF16-exact scale."""
    import torch

    w = weight.detach().cpu().float()
    amax = float(w.abs().max())
    if not math.isfinite(amax) or amax <= 0:
        raise ValueError("an FP8 weight needs a finite, nonzero largest magnitude")
    scale = bf16_ceil(amax / FP8_E4M3_MAX)
    q = (w / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return np.ascontiguousarray(q.view(torch.uint8).numpy()), scale


class FP8Projections:
    """The FP8 projections of one build: activation scales by projection name."""

    def __init__(self, input_scales: dict[str, float]):
        self.input_scales = {name: bf16_ceil(scale) for name, scale in input_scales.items()}

    def __contains__(self, name):
        return name in self.input_scales

    def linear(self, g, x, name):
        """``x @ W^T`` with an FP8 activation and an FP8 weight, BF16 out."""
        weight = g.weights[name + ".weight"]
        packed, weight_scale = quantize_fp8_weight(weight)
        out_features, in_features = packed.shape
        g.keep.append(packed)
        w = g.n.add_constant(
            (out_features, in_features),
            trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size),
        ).get_output(0)
        w = g.n.add_dequantize(
            w, self._scale(g, weight_scale, DEQUANTIZE_TYPE), DEQUANTIZE_TYPE
        ).get_output(0)
        scale = self.input_scales[name]
        a = g.n.add_quantize(x, self._scale(g, scale, x.dtype), trt.DataType.FP8).get_output(0)
        a = g.n.add_dequantize(
            a, self._scale(g, scale, DEQUANTIZE_TYPE), DEQUANTIZE_TYPE
        ).get_output(0)
        if len(x.shape) > 2:
            w = g.reshape(w, (1,) * (len(x.shape) - 2) + (out_features, in_features))
        return g.cast(g.mm(a, w, True), x.dtype)

    @staticmethod
    def _scale(g, value, dtype):
        return g.cast(g.const(np.asarray([value], np.float32)), dtype)


def configure_build(settings) -> None:
    """Builder option of an FP8 build: keep per-layer tactic names, so the FP8 GEMMs can be
    checked with the engine inspector. TensorRT 11.5 fuses the FP8 w1/w3 pair into one dual GEMM,
    which is faster than two GEMMs, so the fusion stays on."""
    settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


# ---- build-time calibration -----------------------------------------------------------------------

_STATES = (
    "Order #48219 arrived with a cracked housing and will not power on. Please send a replacement.",
    "Hi team, I was charged twice for my March invoice (INV-2291). Can you refund the duplicate?",
    "The login page keeps saying my password is wrong even after I reset it three times today.",
    "Shipment 7731 is stuck at the Rotterdam hub since Monday; the customer needs it by Friday.",
    "Our quarterly revenue grew 12 percent, driven by subscriptions, while hardware sales fell.",
    "The patient reports a mild headache for two days, no fever, and normal blood pressure.",
    "def add(a, b):\n    return a - b\n\n# The unit test expects add(2, 3) == 5.",
    "Le colis est arrivé ouvert et il manque deux articles sur cinq.",
    "Die Rechnung enthält einen falschen Steuersatz von 7 statt 19 Prozent.",
    "東京の店舗で購入した商品が初期不良でした。交換をお願いします。",
    "The museum will close at noon on Sunday for maintenance of the climate system.",
    "Great phone, battery lasts two days, but the camera struggles in low light.",
    "Terrible service. Waited forty minutes and the food was cold when it arrived.",
    "Reminder: the board meeting moved to Thursday 3 pm, room 4B, agenda attached.",
    "Server cpu-17 reports 98% memory use and the API latency p99 rose to 2.4 seconds.",
    "A 3-bedroom house with a large garden, close to schools, listed at 450,000 dollars.",
)
_JSON_STATES = (
    {
        "ticket": 5512,
        "customer": {"tier": "gold", "region": "EMEA"},
        "items": [
            {"sku": "A-17", "qty": 2, "status": "damaged"},
            {"sku": "B-04", "qty": 1, "status": "ok"},
        ],
        "notes": "Customer asks for a refund of the damaged items only.",
    },
    {
        "event": "deploy",
        "service": "billing",
        "version": "4.12.0",
        "errors_last_hour": 37,
        "rollback_available": True,
        "owner": None,
        "tags": ["prod", "eu-west-1"],
    },
    {
        "applicant": {"age": 34, "income": 72000, "debts": [1200, 450.5]},
        "requested": 15000,
        "history": {"late_payments": 0, "accounts": 3},
    },
    [
        {"t": 0, "temp": 21.5},
        {"t": 60, "temp": 22.1},
        {"t": 120, "temp": 35.9},
        {"t": 180, "temp": 36.4},
    ],
)
_QUESTIONS = (
    {"type": "noul", "instructions": "Does the sender ask for money back or a replacement?"},
    {
        "type": "score",
        "instructions": "How urgent is this?",
        "criteria": ["Not urgent", "Within a week", "Today", "Immediately"],
    },
    {
        "instructions": "Which team should handle this?",
        "criteria": {
            "support": "Customer support",
            "finance": "Billing and refunds",
            "engineering": "Bugs and outages",
            "other": None,
        },
    },
    {
        "type": "noul",
        "instructions": "Is the content negative in tone?",
        "criteria": {
            "true": "It complains or reports a problem",
            "false": "It is neutral or positive",
        },
    },
    {
        "type": "score",
        "instructions": "Rate the overall sentiment.",
        "criteria": ["Very negative", "Negative", "Neutral", "Positive", "Very positive"],
    },
)
# (width, height): one tile, a wide image split into tiles, and a large one at the pixel cap.
_IMAGE_SIZES = ((256, 256), (512, 384), (1024, 512), (1024, 1024))


def _question_text(question: dict) -> str:
    """The release's question block, with plain option codes."""
    kind = question.get("type", "choice")
    body = question["instructions"]
    if kind == "choice":
        codes = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        lines = [
            f"{codes[i]} {text or label}"
            for i, (label, text) in enumerate(question["criteria"].items())
        ]
        body += "\n\nOptions:\n" + "\n".join(lines) + "\n\nReply with the option code only."
    elif kind == "noul":
        criteria = question.get("criteria")
        if criteria:
            body += f"\nYes: {criteria['true']}\nNo: {criteria['false']}"
        body += "\n\nReply with yes or no only."
    else:
        lines = [f"{i} {label}" for i, label in enumerate(question["criteria"])]
        body += (
            "\n\n" + "\n".join(lines) + f"\n\nReply with a single digit 0-{len(lines) - 1} only."
        )
    return f"{body}<|im_end|>\n<|im_start|>assistant\n"


def _image(index: int, size):
    """A deterministic synthetic RGB image: gradients, stripes, shapes and noise."""
    from PIL import Image, ImageDraw

    width, height = size
    rng = np.random.default_rng(1000 + index)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.stack([x / width, y / height, 0.5 + 0.5 * np.sin((x + 2 * y) / (7 + 5 * index))], -1)
    base = (
        base * 0.7
        + rng.random((height // 8 + 1, width // 8 + 1, 3))
        .repeat(8, 0)
        .repeat(8, 1)[:height, :width]
        * 0.3
    )
    image = Image.fromarray(np.clip(base * 255, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for _ in range(6):
        x0, y0 = int(rng.integers(0, width - 32)), int(rng.integers(0, height - 32))
        x1, y1 = x0 + int(rng.integers(16, width // 3)), y0 + int(rng.integers(16, height // 3))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        (draw.ellipse if rng.random() < 0.5 else draw.rectangle)((x0, y0, x1, y1), fill=color)
    return image


def calibration_prompts():
    """(state text or None, question text, image sizes) of every calibration pass."""
    import json

    states = list(_STATES) + [json.dumps(s, ensure_ascii=False, indent=2) for s in _JSON_STATES]
    # Long states: whole sets of the states above, as one document.
    states.append("\n\n".join(_STATES))
    states.append("\n\n".join(states[:-1] * 3))
    prompts = []
    for i, state in enumerate(states):
        prompts.append((state, _QUESTIONS[i % len(_QUESTIONS)], ()))
    for i, size in enumerate(_IMAGE_SIZES):
        prompts.append((None, _QUESTIONS[i % len(_QUESTIONS)], (size,)))
        prompts.append((_STATES[i], _QUESTIONS[(i + 2) % len(_QUESTIONS)], (size, _IMAGE_SIZES[0])))
    return prompts


def calibrate(root, names) -> dict[str, float]:
    """The activation scale of each named projection, measured on the calibration prompts."""
    try:
        import torch
        from transformers import AutoProcessor, Lfm2VlForConditionalGeneration
    except ImportError as error:
        raise RuntimeError("d1 FP8 calibration requires families/d1/requirements.txt") from error
    if not torch.cuda.is_available():
        raise RuntimeError("d1 FP8 calibration requires CUDA")
    root = str(root)
    processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = (
        Lfm2VlForConditionalGeneration.from_pretrained(
            root,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
        )
        .to("cuda")
        .eval()
    )
    amax = {}
    hooks = []
    try:
        for name in names:
            module = model.get_submodule(name)

            def record(_module, inputs, name=name):
                value = inputs[0].detach().abs().amax().float()
                amax[name] = torch.maximum(amax[name], value) if name in amax else value

            hooks.append(module.register_forward_pre_hook(record))
        with torch.inference_mode():
            image_index = 0
            for state, question, sizes in calibration_prompts():
                images = []
                for size in sizes:
                    images.append(_image(image_index, size))
                    image_index += 1
                markup = ""
                if images:
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                *([{"type": "image"}] * len(images)),
                                {"type": "text", "text": "\x00"},
                            ],
                        }
                    ]
                    rendered = processor.apply_chat_template(
                        messages, add_generation_prompt=False, tokenize=False
                    )
                    head = "<|im_start|>user\n"
                    markup = rendered[rendered.index(head) + len(head) : rendered.index("\x00")]
                text = f"<|startoftext|><|im_start|>user\n{markup}"
                if state is not None:
                    text += f"{state}\n\n\nQUESTION:\n"
                text += _question_text(question)
                if images:
                    inputs = processor(
                        text=[text], images=[images], return_tensors="pt", add_special_tokens=False
                    )
                else:
                    inputs = processor.tokenizer(
                        [text], return_tensors="pt", add_special_tokens=False
                    )
                inputs = {k: v.to("cuda") for k, v in inputs.items() if hasattr(v, "to")}
                model(**inputs, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
        del model
        torch.cuda.empty_cache()
    missing = [name for name in names if name not in amax]
    if missing:
        raise RuntimeError(f"d1 FP8 calibration saw no input for {missing[:3]}")
    scales = {}
    for name in names:
        value = float(amax[name])
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(f"d1 FP8 calibration measured no usable range for {name}")
        scales[name] = value / FP8_E4M3_MAX
    return scales
