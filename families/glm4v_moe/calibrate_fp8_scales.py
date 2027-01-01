# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the FP8 activation scales of a GLM-4.5V checkpoint.

Not used when building an engine. Calibrate each supported checkpoint once and commit the
updated ``fp8_activation_scales.json``::

    python -m families.glm4v_moe.calibrate_fp8_scales \\
        --model-dir <original BF16 checkpoint> --samples samples.jsonl

``samples.jsonl`` holds one JSON object per line: ``image`` (an RGB image file), ``prompt``
(the user text) and an optional ``suffix`` (answer text appended after the chat template).
Each sample is the 224x224 image in the chat template, cut to the 128-token profile. The BF16
model runs in PyTorch over the samples and the largest absolute input of every quantized
projection is recorded (the ModelOpt ``max`` statistic): q/k/v, the attention output, the MLP
gate/up, the dense or shared down projection, and the routed down projection over the tokens
routed to each expert. It stores ``amax / 448`` under the checkpoint key, and ``null`` for a
down input above ``OUTLIER_RATIO`` x the median of its kind (it stays BF16). Needs a GPU with
room for the BF16 model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    expected_names,
    outlier_scales,
    scale_key,
    scale_name,
)

PROFILE_TOKENS = 128
IMAGE_SIZE = 224
# Linear modules of a decoder layer and the activation scale their input sets.
LINEAR_INPUTS = {
    "self_attn.q_proj": "qkv",
    "self_attn.k_proj": "qkv",
    "self_attn.v_proj": "qkv",
    "self_attn.o_proj": "o",
    "mlp.gate_proj": "gate_up",
    "mlp.up_proj": "gate_up",
    "mlp.down_proj": "down",
    "mlp.shared_experts.gate_proj": "gate_up",
    "mlp.shared_experts.up_proj": "gate_up",
    "mlp.shared_experts.down_proj": "down",
}


def sample_inputs(processor, sample: dict):
    """Processor inputs of one sample: image chat prompt plus answer, cut to the profile."""
    from PIL import Image

    with Image.open(sample["image"]) as source:
        image = source.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": sample["prompt"]}]}
    ]
    text = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(images=image, text=text, return_tensors="pt")
    room = PROFILE_TOKENS - inputs.input_ids.shape[1]
    suffix = sample.get("suffix", "")
    if room > 0 and suffix:
        extra = processor.tokenizer.encode(suffix, add_special_tokens=False)[:room]
        text += processor.tokenizer.decode(extra)
        inputs = processor(images=image, text=text, return_tensors="pt")
    return inputs


def record_amax(model, processor, samples: list[dict]) -> tuple[dict[str, float], dict]:
    """Largest input per quantized projection input; tokens routed to each expert."""
    import torch

    amax: dict[str, float] = {}
    counts: dict[int, list[int]] = {}

    def note(name: str, value) -> None:
        amax[name] = max(amax.get(name, 0.0), float(value))

    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        """The reference expert loop with the routed down-input statistics recorded."""
        layer = self.calibration_layer
        tokens = counts.setdefault(layer, [0] * self.num_experts)
        output = torch.zeros_like(hidden_states)
        for expert in range(self.num_experts):
            token_idx, slot = torch.where(top_k_index == expert)
            if token_idx.numel() == 0:
                continue
            tokens[expert] += int(token_idx.numel())
            gate, up = torch.nn.functional.linear(
                hidden_states[token_idx], self.gate_up_proj[expert]
            ).chunk(2, dim=-1)
            inner = self.act_fn(gate) * up
            note(scale_name(layer, "experts_down"), inner.abs().amax())
            result = torch.nn.functional.linear(inner, self.down_proj[expert])
            result = result * top_k_weights[token_idx, slot, None]
            output.index_add_(0, token_idx, result.to(output.dtype))
        return output

    handles = []
    layers = model.model.language_model.layers
    for index, layer in enumerate(layers):
        for path, kind in LINEAR_INPUTS.items():
            module = layer
            for part in path.split("."):
                module = getattr(module, part, None)
                if module is None:
                    break
            if module is None:
                continue
            name = scale_name(index, kind)
            handles.append(
                module.register_forward_pre_hook(
                    lambda _m, args, name=name: note(name, args[0].abs().amax())
                )
            )
        if hasattr(layer.mlp, "experts"):
            layer.mlp.experts.calibration_layer = index
    experts_class = type(
        next(layer.mlp.experts for layer in layers if hasattr(layer.mlp, "experts"))
    )
    original = experts_class.forward
    experts_class.forward = experts_forward
    try:
        with torch.inference_mode():
            for sample in samples:
                inputs = sample_inputs(processor, sample).to(model.device)
                model(**inputs)
    finally:
        experts_class.forward = original
        for handle in handles:
            handle.remove()
    return amax, counts


def calibrate(model_dir: Path, samples_path: Path, out: Path | None = None) -> None:
    """Calibrate the BF16 checkpoint and store its scales under its key."""
    import torch
    from transformers import (
        AutoTokenizer,
        Glm4vImageProcessor,
        Glm4vMoeForConditionalGeneration,
        Glm4vProcessor,
        Glm4vVideoProcessor,
    )

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_config = config["text_config"]
    samples = [
        json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line
    ]
    processor = Glm4vProcessor(
        image_processor=Glm4vImageProcessor.from_pretrained(model_dir),
        tokenizer=AutoTokenizer.from_pretrained(model_dir),
        video_processor=Glm4vVideoProcessor.from_pretrained(model_dir),
    )
    model = Glm4vMoeForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    )
    model = model.cuda().eval()
    norm = model.model.language_model.norm.weight.detach().float().cpu().numpy()
    key = scale_key(text_config, norm)
    amax, counts = record_amax(model, processor, samples)
    names = expected_names(text_config)
    missing = [name for name in names if not amax.get(name, 0.0) > 0]
    if missing:
        raise RuntimeError(f"no calibrated activation amax for {missing}")
    idle = {layer: sum(c == 0 for c in values) for layer, values in counts.items() if 0 in values}
    print(f"experts that received no calibration token, per layer: {idle}")
    scales = outlier_scales({name: amax[name] / FP8_E4M3_MAX for name in names})
    print("unquantized down projections:", [n for n, value in scales.items() if value is None])
    path = out or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {"samples": len(samples), "scales": scales}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and calibrate."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="scale file (default: the family)")
    args = parser.parse_args()
    calibrate(args.model_dir, args.samples, args.out)


if __name__ == "__main__":
    main()
