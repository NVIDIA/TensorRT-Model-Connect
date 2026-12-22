# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of VibeVoice-1.5B.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.vibevoice.calibrate_scales --model-dir <original checkpoint> \\
        --tokenizer-dir <Qwen/Qwen2.5-1.5B snapshot> --scripts <scripts.jsonl>

Each line of the scripts file is a JSON object ``{"text": ..., "seed": ...}``,
optionally with ``"voice_text"`` and ``"voice_seed"``: the model first speaks
``voice_text`` and then clones that voice for ``text``. The Transformers
implementation (``VibeVoiceForConditionalGeneration``, BF16, the tensors of the
original checkpoint) synthesizes every script, so the language model and the
diffusion head see the prompt, speech and control-token rows and the denoising
steps the engines see. Forward pre-hooks record ``max(abs(input))`` of every
quantized projection; the file stores that maximum divided by 448 (the statistic
of ModelOpt ``FP8_DEFAULT_CFG`` max calibration). A scale more than 20 times the
median of its kind is stored as ``null`` (that projection stays BF16). The entry
is keyed by the model config and the first values of the final norm weight.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    HEAD_PROJECTIONS,
    LM_PROJECTIONS,
    head_name,
    lm_name,
    projection_names,
)

OUTLIER_RATIO = 20.0
DEFAULT_MAX_NEW_TOKENS = 300
_LM = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.("
    + "|".join(re.escape(stem) for stem, _ in LM_PROJECTIONS)
    + r")$"
)
_HEAD = re.compile(
    r"^model\.diffusion_head\.layers\.(\d+)\.("
    + "|".join(re.escape(stem) for stem, _ in HEAD_PROJECTIONS)
    + r")$"
)


def projection_name(module_name: str) -> str | None:
    """Scale-file name of a quantized projection of the Transformers model, else None."""
    match = _LM.match(module_name)
    if match is not None:
        return lm_name(int(match.group(1)), dict(LM_PROJECTIONS)[match.group(2)])
    match = _HEAD.match(module_name)
    if match is not None:
        return head_name(int(match.group(1)), dict(HEAD_PROJECTIONS)[match.group(2)])
    return None


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its kind with None.

    A kind is the part and the projection (``lm.*.w_down``, ``head.*.w_up``).
    """
    result: dict[str, float | None] = dict(scales)
    kinds: dict[str, dict[str, float]] = {}
    for name, value in scales.items():
        part, _, stem = name.split(".")
        kinds.setdefault(f"{part}.{stem}", {})[name] = value
    for kind in kinds.values():
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def read_scripts(path: Path) -> list[dict]:
    scripts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if not isinstance(item.get("text"), str) or type(item.get("seed")) is not int:
                raise ValueError(f"calibration script needs a text and an integer seed: {line}")
            scripts.append(item)
    if not scripts:
        raise ValueError(f"no calibration scripts in {path}")
    return scripts


def _synthesize(model, processor, text: str, seed: int, max_new_tokens: int, voice=None):
    import torch

    from .tests.host_fixtures import _turns

    conversation = []
    seen = False
    for speaker, body in _turns(text):
        content = [{"type": "text", "text": body}]
        if voice is not None and not seen:
            content.append({"type": "audio", "audio": voice})
            seen = True
        conversation.append({"role": str(speaker), "content": content})
    inputs = processor.apply_chat_template(
        conversation,
        tokenize=True,
        return_dict=True,
        add_generation_prompt=True,
        return_tensors="pt",
        processor_kwargs={"sampling_rate": 24000},
    ).to(model.device)
    if "input_values" in inputs:
        inputs["input_values"] = inputs["input_values"].to(model.dtype)
    torch.manual_seed(seed)
    with torch.inference_mode():
        audio = model.generate(**inputs, max_new_tokens=max_new_tokens)
    if audio[0] is None:
        return None
    return audio[0].float().cpu().numpy().reshape(-1)


def calibrate(
    model_dir: Path,
    tokenizer_dir: Path,
    scripts: list[dict],
    out: Path | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> tuple[dict, dict]:
    """Record the input maxima; return the stored entry (outliers as None) and the raw scales."""
    import torch

    from . import config as config_module
    from .quantization import final_norm_head, scale_key
    from .tests import reference
    from .weights import Checkpoint

    cfg = config_module.load(model_dir)
    model = reference.load_reference(model_dir, torch.bfloat16, "cuda")
    processor = reference.reference_processor(tokenizer_dir, cfg.acoustic.hop_length)
    maxima: dict[str, float] = {}
    hooks = []
    for name, module in model.named_modules():
        key = projection_name(name)
        if key is None:
            continue

        def record(module, args, key=key):
            maxima[key] = max(maxima.get(key, 0.0), float(args[0].detach().abs().max()))

        hooks.append(module.register_forward_pre_hook(record))
    try:
        for index, script in enumerate(scripts):
            voice = None
            if script.get("voice_text"):
                voice = _synthesize(
                    model,
                    processor,
                    script["voice_text"],
                    int(script["voice_seed"]),
                    max_new_tokens,
                )
            audio = _synthesize(
                model, processor, script["text"], script["seed"], max_new_tokens, voice
            )
            frames = 0 if audio is None else audio.size // cfg.acoustic.hop_length
            print(f"script {index + 1}/{len(scripts)}: {frames} frames", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    expected = projection_names(cfg)
    if sorted(maxima) != sorted(expected) or not all(value > 0 for value in maxima.values()):
        raise RuntimeError(
            f"calibrated {len(maxima)} of {len(expected)} projections, or one saw no data"
        )
    scales = {name: value / FP8_E4M3_MAX for name, value in maxima.items()}
    weights = Checkpoint(model_dir, cfg)
    norm = weights.f32("model.language_model.norm.weight")
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(drop_outliers(scales).items())),
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(cfg)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry, scales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True, help="original checkpoint")
    parser.add_argument("--tokenizer-dir", type=Path, required=True, help="Qwen2.5 tokenizer")
    parser.add_argument("--scripts", type=Path, required=True, help="JSON lines of scripts")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    entry, _ = calibrate(
        args.model_dir,
        args.tokenizer_dir,
        read_scripts(args.scripts),
        args.out,
        args.max_new_tokens,
    )
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
