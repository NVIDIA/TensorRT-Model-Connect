# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the Mllama language model.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.mllama.calibrate_scales --model-dir <checkpoint> --samples <jsonl>

The original checkpoint runs in PyTorch (BF16) under ModelOpt ``FP8_DEFAULT_CFG``
(max calibration; only the decoder projections the recipe lists are
calibrated). Each sample is one image, a user question and a teacher-forced
answer (a news or Wikipedia passage) in the checkpoint's chat template, so the
language model sees prompt rows before and after the image token and answer
rows. The vision encoder hands the projector the input of each listed
intermediate layer, as Meta's reference and this family do (transformers 4.55
and later hand it each layer's output). The file stores
``input_quantizer.amax / 448`` of every listed projection; a scale more than 20
times the median of its projection kind is stored as ``null`` (that projection
stays unquantized).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    CROSS_ATTENTION_PROJECTIONS,
    FP8_E4M3_MAX,
    SELF_ATTENTION_PROJECTIONS,
)

OUTLIER_RATIO = 20.0
UNQUANTIZED = (
    "*vision_model*",
    "*multi_modal_projector*",
    "*lm_head*",
    "*cross_attn.k_proj*",
    "*cross_attn.v_proj*",
)
_STEMS = dict(SELF_ATTENTION_PROJECTIONS + CROSS_ATTENTION_PROJECTIONS)
_PROJECTION = re.compile(
    r"^(?:model\.)?language_model\.(?:model\.)?layers\.(\d+)\.("
    + "|".join(re.escape(hf) for hf in _STEMS)
    + r")$"
)


def projection_name(module_name: str, cross_attention_layers) -> str | None:
    """``layer.N.<stem>`` of a listed decoder projection module name, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    layer, hf = int(match.group(1)), match.group(2)
    cross = layer in cross_attention_layers
    if hf.startswith("self_attn.") and cross or hf.startswith("cross_attn.") and not cross:
        return None
    return f"layer.{layer}.{_STEMS[hf]}"


def scale_group(name: str, cross_attention_layers) -> str:
    """Outlier group of ``layer.N.<stem>``: attention stems per layer kind, MLP stems shared."""
    _, layer, stem = name.split(".", 2)
    if stem in ("w_gate", "w_up", "w_down"):
        return stem
    return ("cross." if int(layer) in cross_attention_layers else "self.") + stem


def drop_outliers(scales: dict[str, float], cross_attention_layers) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its group (``scale_group``) with None."""
    result: dict[str, float | None] = dict(scales)
    groups: dict[str, dict[str, float]] = {}
    for name, value in scales.items():
        groups.setdefault(scale_group(name, cross_attention_layers), {})[name] = value
    for group in groups.values():
        median = statistics.median(group.values())
        for name, value in group.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def use_reference_intermediate_features() -> None:
    """Make transformers' vision encoder report each layer's input, as Meta's reference does.

    transformers 4.55 and later report each layer's output, so the projector
    reads features one layer later than the reference and this family.
    """
    from transformers.modeling_outputs import BaseModelOutput
    from transformers.models.mllama import modeling_mllama

    def forward(self, hidden_states, attention_mask=None, **_):
        states = ()
        for layer in self.layers:
            states = states + (hidden_states,)
            hidden_states = layer(hidden_state=hidden_states, attention_mask=attention_mask)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=states)

    modeling_mllama.MllamaVisionEncoder.forward = forward


def model_inputs(processor, sample: dict):
    """Processor inputs of one sample with its answer appended to the prompt rows."""
    import torch
    from PIL import Image

    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": sample["prompt"]}]}
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    with Image.open(sample["image"]) as image:
        inputs = processor(
            text=prompt, images=image.convert("RGB"), add_special_tokens=False, return_tensors="pt"
        )
    suffix = processor.tokenizer(
        sample["suffix"], add_special_tokens=False, return_tensors="pt"
    ).input_ids
    ids = torch.cat([inputs["input_ids"], suffix], dim=1)
    # Answer rows attend to the image like the last prompt row.
    mask = inputs["cross_attention_mask"]
    mask = torch.cat([mask, mask[:, -1:].expand(-1, suffix.shape[1], -1, -1)], dim=1)
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "pixel_values": inputs["pixel_values"],
        "aspect_ratio_ids": inputs["aspect_ratio_ids"],
        "aspect_ratio_mask": inputs["aspect_ratio_mask"],
        "cross_attention_mask": mask,
    }


def calibrate(model_dir: Path, samples: list[dict], out: Path | None = None) -> tuple[dict, dict]:
    """Run ModelOpt FP8 calibration over ``samples`` (``image``, ``prompt``, ``suffix``).

    Returns the stored entry (outliers as None) and the raw scales.
    """
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoProcessor, MllamaForConditionalGeneration

    from .checkpoint import CheckpointWeights
    from .config import ModelConfig
    from .quantization import final_norm_head, scale_key, scale_names

    text = ModelConfig.from_dir(model_dir).text
    use_reference_intermediate_features()
    processor = AutoProcessor.from_pretrained(model_dir, use_fast=False)
    model = (
        MllamaForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16)
        .cuda()
        .eval()
    )

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for sample in samples:
                inputs = model_inputs(processor, sample)
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                calibration_model(**{key: value.cuda() for key, value in inputs.items()})

    # The vision model, the projector, the head and the image key / value
    # projections stay unquantized while the decoder calibrates.
    quant_cfg = {
        **mtq.FP8_DEFAULT_CFG,
        "quant_cfg": [
            *mtq.FP8_DEFAULT_CFG["quant_cfg"],
            *({"quantizer_name": name, "enable": False} for name in UNQUANTIZED),
        ],
    }
    model = mtq.quantize(model, quant_cfg, forward_loop)
    scales = {}
    for name, module in model.named_modules():
        key = projection_name(name, text.cross_attention_layers)
        if key is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is None or not float(amax) > 0:
            raise RuntimeError(f"{name} has no calibrated activation amax")
        scales[key] = float(amax) / FP8_E4M3_MAX
    if sorted(scales) != sorted(scale_names(text)):
        raise RuntimeError(
            f"calibrated {len(scales)} projections, expected {len(scale_names(text))}"
        )
    norm = CheckpointWeights(model_dir)["text.norm.weight"]
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(drop_outliers(scales, text.cross_attention_layers).items())),
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(text)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry, scales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--samples",
        type=Path,
        required=True,
        help="JSONL with image (path), prompt and suffix per line",
    )
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.samples.read_text().splitlines() if line]
    entry, _ = calibrate(args.model_dir, samples, args.out)
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
