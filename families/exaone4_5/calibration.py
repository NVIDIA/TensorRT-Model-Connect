# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-time FP8 activation calibration for the EXAONE 4.5 text decoder.

The BF16 decoder runs layer by layer in PyTorch over :data:`PROMPTS` in the chat
format of the native runtime; only one layer's weights are on the GPU at a time.
Each MLP projection input records ``max(abs(x))``; the FP8 scale is ``amax / 448``
in most layers. The prompts are text only, and in the first layers the MLP inputs at
image rows are larger (measured with Transformers on sign and photo images: up to
4.7x the text range at the gate/up input and up to 24x at the down input in layers
0 to 11, at most 2x after). The first :data:`HEADROOM_LAYERS` layers therefore use
``HEADROOM * amax / 448``; without it a one-word OCR answer changed on B300. Nothing
is written to disk.
"""

from __future__ import annotations

import numpy as np

from .checkpoint import TEXT
from .quantization import FP8_MAX, LayerScales
from .rope import text_rope_tables

# Image-row headroom of the first layers; see the module docstring.
HEADROOM = 8.0
HEADROOM_LAYERS = 12

# Short chat turns in the runtime's format; each pairs a user prompt with an answer so
# that answer-side activations are measured too. English, Korean, code and math.
PROMPTS = (
    (
        "What is the capital of France? Answer in one sentence.",
        "The capital of France is Paris, which is also its largest city.",
    ),
    (
        "Summarize why photosynthesis is important for life on Earth.",
        "Photosynthesis turns sunlight, water and carbon dioxide into sugar and oxygen. "
        "It feeds almost every food chain, keeps oxygen in the air and removes carbon "
        "dioxide from the atmosphere.",
    ),
    (
        "Write a Python function that checks whether a string is a palindrome.",
        "def is_palindrome(text: str) -> bool:\n"
        "    cleaned = [c.lower() for c in text if c.isalnum()]\n"
        "    return cleaned == cleaned[::-1]\n\n"
        "print(is_palindrome('A man, a plan, a canal: Panama'))  # True",
    ),
    (
        "한국의 수도는 어디이며, 그 도시의 특징을 두 문장으로 설명해 주세요.",
        "한국의 수도는 서울입니다. 서울은 한강을 중심으로 발달한 대도시로, 정치와 경제, "
        "문화의 중심지이며 오래된 궁궐과 현대적인 건물이 함께 있습니다.",
    ),
    (
        "If a train travels 180 kilometers in 2.5 hours, what is its average speed?",
        "Average speed is distance divided by time: 180 km / 2.5 h = 72 km/h.",
    ),
    (
        "Explain the difference between RAM and storage in simple terms.",
        "RAM is the short-term memory a computer uses while it works; it is fast but "
        "loses its contents when the power is off. Storage, such as an SSD, keeps files "
        "permanently but is slower to read and write.",
    ),
    (
        "Solve for x: 3x + 7 = 22. Show the steps.",
        "Subtract 7 from both sides: 3x = 15. Divide both sides by 3: x = 5. "
        "Check: 3 * 5 + 7 = 22.",
    ),
    (
        "Write SQL that returns the ten customers with the highest total order value.",
        "SELECT c.id, c.name, SUM(o.amount) AS total\n"
        "FROM customers AS c\n"
        "JOIN orders AS o ON o.customer_id = c.id\n"
        "GROUP BY c.id, c.name\n"
        "ORDER BY total DESC\n"
        "LIMIT 10;",
    ),
    (
        "Read the text in this receipt: 'Coffee 4.50, Bagel 3.25, Tax 0.62, Total 8.37'. "
        "What is the total?",
        "The total on the receipt is 8.37.",
    ),
    (
        "인공지능이 의료 분야에서 활용되는 예를 세 가지 들어 주세요.",
        "첫째, 영상 의학에서 X선이나 CT 사진을 분석해 질병을 찾습니다. 둘째, 환자 기록을 "
        "바탕으로 위험도를 예측합니다. 셋째, 신약 후보 물질을 빠르게 탐색합니다.",
    ),
    (
        "Describe the water cycle for a ten-year-old.",
        "The sun warms water in oceans and lakes so it rises into the air as vapor. "
        "High up it cools into tiny drops that make clouds. When the drops get heavy they "
        "fall as rain or snow, flow into rivers and go back to the sea, and the cycle "
        "starts again.",
    ),
    (
        "Translate into English: '오늘 회의는 오후 세 시로 변경되었습니다.'",
        "Today's meeting has been moved to 3 p.m.",
    ),
    (
        "List the planets of the solar system in order from the Sun.",
        "Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus and Neptune.",
    ),
    (
        "What does this Python code print? print(sum(i * i for i in range(4)))",
        "It adds the squares 0 + 1 + 4 + 9, so it prints 14.",
    ),
    (
        "Give three tips for writing a clear technical report.",
        "1. State the goal and the result in the first paragraph.\n"
        "2. Put numbers in tables with units and the setup next to them.\n"
        "3. Use short sentences and define every abbreviation once.",
    ),
    (
        "A table lists: Model A 12.5 ms, Model B 9.8 ms, Model C 15.1 ms. Which is fastest "
        "and by how much compared with the slowest?",
        "Model B is fastest at 9.8 ms. Model C is slowest at 15.1 ms, so B is 5.3 ms "
        "faster, about 1.54 times the speed of C.",
    ),
)


def _tokens(tokenizer) -> list[list[int]]:
    sequences = []
    for prompt, answer in PROMPTS:
        text = (
            f"<|user|>\n{prompt}<|endofturn|>\n<|assistant|>\n<think>\n\n</think>\n\n"
            f"{answer}<|endofturn|>\n"
        )
        sequences.append(tokenizer.encode(text, add_special_tokens=False).ids)
    return sequences


def calibrate(ck, config, tokenizer) -> tuple[LayerScales, ...]:
    """Run the BF16 text decoder over :data:`PROMPTS`; return per-layer FP8 input scales."""
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as error:
        raise RuntimeError("EXAONE 4.5 FP8 builds need PyTorch for calibration") from error
    if not torch.cuda.is_available():
        raise RuntimeError("EXAONE 4.5 FP8 calibration needs a CUDA GPU")
    text = config.text
    heads, kv_heads, dim, eps = text.heads, text.kv_heads, text.head_dim, text.rms_eps
    device = torch.device("cuda")

    def tensor(name):
        array = np.ascontiguousarray(ck.get(name))
        return torch.from_numpy(array.view(np.int16)).to(device).view(torch.bfloat16)

    def rms_norm(x, weight):
        wide = x.float()
        wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + eps)
        return weight * wide.to(torch.bfloat16)

    sequences = _tokens(tokenizer)
    longest = max(len(ids) for ids in sequences)
    cos, sin = (torch.from_numpy(t).to(device) for t in text_rope_tables(text.rope, dim, longest))

    def rotate(x):  # x [heads, rows, dim], half-split rotation in FP32
        rows = x.shape[1]
        c, s = cos[:rows], sin[:rows]
        first, second = x.float().chunk(2, dim=-1)
        out = torch.cat((first * c - second * s, second * c + first * s), dim=-1)
        return out.to(torch.bfloat16)

    embedding = tensor(f"{TEXT}.embed_tokens.weight")
    states = [embedding[torch.tensor(ids, device=device)] for ids in sequences]
    del embedding
    scales = []
    with torch.inference_mode():
        for index, local in enumerate(text.local_attention):
            prefix = f"{TEXT}.layers.{index}"
            w = {
                name: tensor(f"{prefix}.{name}.weight")
                for name in (
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "self_attn.q_norm",
                    "self_attn.k_norm",
                    "post_attention_layernorm",
                    "post_feedforward_layernorm",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                )
            }
            amax = dict.fromkeys(("gate_up", "down"), 0.0)
            for position, hidden in enumerate(states):
                rows = hidden.shape[0]
                q = (hidden @ w["self_attn.q_proj"].T).view(rows, heads, dim)
                k = (hidden @ w["self_attn.k_proj"].T).view(rows, kv_heads, dim)
                v = (hidden @ w["self_attn.v_proj"].T).view(rows, kv_heads, dim)
                q = rms_norm(q, w["self_attn.q_norm"]).transpose(0, 1)
                k = rms_norm(k, w["self_attn.k_norm"]).transpose(0, 1)
                v = v.transpose(0, 1)
                if local:
                    q, k = rotate(q), rotate(k)
                k = k.repeat_interleave(heads // kv_heads, dim=0)
                v = v.repeat_interleave(heads // kv_heads, dim=0)
                window = text.sliding_window if local else None
                mask = None
                if window is not None and rows > window:
                    i = torch.arange(rows, device=device)
                    mask = (i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] < window)
                context = functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=mask is None
                )
                context = context.transpose(0, 1).reshape(rows, heads * dim)
                attended = context @ w["self_attn.o_proj"].T
                hidden = hidden + rms_norm(attended, w["post_attention_layernorm"])
                amax["gate_up"] = max(amax["gate_up"], float(hidden.abs().max()))
                gate = (hidden @ w["mlp.gate_proj"].T).float()
                up = (hidden @ w["mlp.up_proj"].T).float()
                activated = (functional.silu(gate) * up).to(torch.bfloat16)
                amax["down"] = max(amax["down"], float(activated.abs().max()))
                output = activated @ w["mlp.down_proj"].T
                states[position] = hidden + rms_norm(output, w["post_feedforward_layernorm"])
            del w
            factor = HEADROOM if index < HEADROOM_LAYERS else 1.0
            scales.append(
                LayerScales(**{name: factor * value / FP8_MAX for name, value in amax.items()})
            )
    del states
    torch.cuda.empty_cache()
    return tuple(scales)
