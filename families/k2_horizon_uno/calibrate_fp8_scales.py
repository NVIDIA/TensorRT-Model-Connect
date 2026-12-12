# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for K2-Horizon-Uno (base plus adapter).

Not used when building an engine. Calibrate each supported base and adapter once and commit the
updated ``fp8_activation_scales.json``::

    python -m families.k2_horizon_uno.calibrate_fp8_scales fetch --out prompts.jsonl
    python -m families.k2_horizon_uno.calibrate_fp8_scales calibrate \
        --base-dir <original BF16 K2-Horizon-7B checkpoint> \
        --adapter-dir <K2-Horizon-7B-Uno adapter> --prompts prompts.jsonl

``calibrate`` loads the BF16 base model in PyTorch (the checkpoint's own remote code), adds the
Uno LoRA of every projection as a conditional branch (``x W + mask * 64 * (x A) B``, the same
math as the engine), runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) with the LoRA matrices
excluded, and stores ``input_quantizer.amax / 448`` of every base projection under the key of
``quantization.scale_key``. ``fetch`` needs network access; ``calibrate`` needs a GPU.

The engine runs two kinds of rows through the same base weights: verifier and prompt rows (LoRA
mask 0, the plain base model) and draft rows (LoRA mask 1, random noise tokens after the last
committed token). Each calibration sample is therefore fed twice, as ``ids + 7 noise tokens`` and
``ids[:half] + 7 noise tokens``, with the mask set only on the noise rows, so the scales cover
both kinds of rows.

The calibration set mixes chat, code, math and science conversations of the Nemotron
post-training set (the user turn through the chat template of the checkpoint, then the
assistant answer with its reasoning as plain text) with raw news articles of cnn_dailymail.

Two kinds of projections are not quantized; their entries are stored as ``null``, so the build
leaves them in bf16 on purpose (a projection that is missing from the file is an error):

- every projection of the first two decoder layers (``_BF16_LEADING_LAYERS``): on the
  K2-Horizon-7B base they carry most of the FP8 loss, and
- a projection whose input has a massive activation (scale more than 20 times the median of the
  same projection in the other layers).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTIONS, scale_key

_NEMOTRON = "nvidia/Nemotron-Post-Training-Dataset-v1"
# One parquet shard per split is enough for the calibration and the held-out sets.
_NEMOTRON_FILES = {
    "chat": "data/chat-00000-of-00008.parquet",
    "code": "data/code-00000-of-00183.parquet",
    "math": "data/math-00000-of-00159.parquet",
    "stem": "data/stem-00000-of-00660.parquet",
}
_NEWS = "abisee/cnn_dailymail"
_NEWS_FILE = "3.0.0/train-00000-of-00003.parquet"
_ROW_STRIDE = 37  # neighbouring rows of a split often repeat one question
_MIN_CHARS = 200
# The base Linear of a projection after ``_add_conditional_lora`` wrapped it.
_PROJECTION_NAME = re.compile(
    r"layers\.(\d+)\.(" + "|".join(re.escape(stem) for stem, _ in PROJECTIONS) + r")\.base$"
)
_WEIGHT_STEM = dict(PROJECTIONS)
_OUTLIER_RATIO = 20.0
_BF16_LEADING_LAYERS = 2
_DRAFT_ROWS = 7  # noise rows of one draft block (block length 8 minus the seed row)


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """Split off projections whose input scale is far above the median of the same projection.

    Returns the kept scales and the sorted names of the projections left unquantized.
    """
    by_stem: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_stem.setdefault(name.split(".", 2)[2], []).append(value)
    median = {stem: statistics.median(values) for stem, values in by_stem.items()}
    kept, excluded = {}, []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median[name.split(".", 2)[2]]:
            excluded.append(name)
        else:
            kept[name] = value
    return kept, sorted(excluded)


def recipe_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Apply the recipe to calibrated scales: ``null`` for the leading layers and the outliers.

    Returns the table to store (sorted by name) and the sorted names of the outliers.
    """
    kept, excluded = split_outlier_scales(scales)
    table: dict[str, float | None] = {**kept, **dict.fromkeys(excluded)}
    for name in table:
        if int(name.split(".")[1]) < _BF16_LEADING_LAYERS:
            table[name] = None
    return dict(sorted(table.items())), excluded


def _read_parquet(repo_id: str, filename: str, columns: list[str]) -> list[dict]:
    """Download one dataset parquet file (cached by the Hub client) and return its rows."""
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id, filename, repo_type="dataset")
    return parquet.read_table(path, columns=columns).to_pylist()


def _nemotron_rows(rows: list[dict], split: str, count: int, start: int) -> list[dict]:
    """Pick ``count`` conversations of one split, every ``_ROW_STRIDE``-th row from ``start``."""
    picked = []
    for item in rows[start::_ROW_STRIDE]:
        messages = [
            {"role": m["role"], "content": m["content"]}
            for m in item["messages"]
            if m["role"] in ("user", "assistant")
        ]
        answer = next((m["content"] for m in messages if m["role"] == "assistant"), "")
        if len(answer or "") < _MIN_CHARS:
            continue
        picked.append({"split": split, "messages": messages})
        if len(picked) == count:
            break
    return picked


def fetch_prompts(out: Path, per_split: int, news: int, start: int = 0) -> None:
    """Write Nemotron chat, code, math and science conversations and news articles as JSONL."""
    rows: list[dict] = []
    for split, filename in _NEMOTRON_FILES.items():
        rows += _nemotron_rows(
            _read_parquet(_NEMOTRON, filename, ["messages"]), split, per_split, start
        )
    articles = _read_parquet(_NEWS, _NEWS_FILE, ["article"])
    for item in articles[start::_ROW_STRIDE]:
        if len(rows) >= per_split * len(_NEMOTRON_FILES) + news:
            break
        if len(item["article"]) >= _MIN_CHARS:
            rows.append({"split": "news", "text": item["article"]})
    out.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} prompts to {out}")


def render_prompt(tokenizer, row: dict) -> str:
    """Render one sample as the model sees it.

    A conversation is the user turn through the chat template (when it has a user turn and the
    tokenizer has a template) followed by the assistant answer as plain text, so the reasoning
    part of the answer is kept. A news row is its raw text. Plain text starts with the BOS token,
    as the chat template does.
    """
    bos = getattr(tokenizer, "bos_token", None) or ""
    if "text" in row:
        return bos + row["text"]
    messages = row["messages"]
    user = [
        m for m in messages if m["role"] == "user" and (m["content"] or "").strip() not in ("", "-")
    ]
    answer = "\n\n".join(m["content"] for m in messages if m["role"] == "assistant")
    if user and getattr(tokenizer, "chat_template", None):
        prefix = tokenizer.apply_chat_template(user[:1], tokenize=False, add_generation_prompt=True)
        return prefix + answer
    return bos + "\n\n".join([m["content"] for m in user[:1]] + [answer])


def draft_samples(ids: list[int], noise: list[int]) -> list[tuple[list[int], list[float]]]:
    """Return the two calibration inputs of one sample and their LoRA masks.

    ``ids + noise`` and ``ids[:half] + noise``; the mask is 1 only on the noise (draft) rows.
    """
    samples = []
    for prefix in (ids, ids[: max(1, len(ids) // 2)]):
        samples.append((prefix + noise, [0.0] * len(prefix) + [1.0] * len(noise)))
    return samples


def _add_conditional_lora(model, adapter_path: Path, rank: int, scale: float):
    """Wrap every Uno target projection as ``base(x) + mask * scale * lora_B(lora_A(x))``.

    Returns the one-element list that holds the current ``[1, T, 1]`` mask tensor.
    """
    import torch
    from safetensors.torch import load_file

    adapter = load_file(str(adapter_path))
    holder: list = [None]

    class ConditionalLoRA(torch.nn.Module):
        """Base Linear plus the masked LoRA branch of one projection."""

        def __init__(self, base, lora_a, lora_b):
            super().__init__()
            self.base = base
            self.lora_A = torch.nn.Linear(lora_a.shape[1], rank, bias=False)
            self.lora_B = torch.nn.Linear(rank, lora_b.shape[0], bias=False)
            self.lora_A.weight.data = lora_a
            self.lora_B.weight.data = lora_b

        def forward(self, x):
            delta = self.lora_B(self.lora_A(x)) * scale
            return self.base(x) + delta * holder[0].to(delta.dtype)

    wrapped = 0
    for name, module in list(model.named_modules()):
        for stem, _ in PROJECTIONS:
            scope, attr = stem.split(".")
            child = getattr(getattr(module, scope, None), attr, None)
            if child is None or not re.search(r"layers\.\d+$", name):
                continue
            prefix = f"{name}.{stem}"
            lora_a = adapter[f"{prefix}.lora_A.weight"].to(child.weight.device, child.weight.dtype)
            lora_b = adapter[f"{prefix}.lora_B.weight"].to(child.weight.device, child.weight.dtype)
            setattr(getattr(module, scope), attr, ConditionalLoRA(child, lora_a, lora_b))
            wrapped += 1
    if wrapped != len(adapter) // 2:
        raise RuntimeError(f"wrapped {wrapped} projections, adapter has {len(adapter) // 2}")
    return holder


def _without_lora_quantizers(config: dict) -> dict:
    """Return a copy of the ModelOpt config that leaves the LoRA matrices unquantized."""
    import copy

    config = copy.deepcopy(config)
    if isinstance(config["quant_cfg"], list):
        config["quant_cfg"].append({"quantizer_name": "*lora_*", "enable": False})
    else:
        config["quant_cfg"]["*lora_*"] = {"enable": False}
    return config


def calibrate(base_dir: Path, adapter_dir: Path, prompts: Path, max_tokens: int) -> None:
    """Run ModelOpt FP8 calibration on the BF16 base plus Uno LoRA and store the scales."""
    import modelopt.torch.quantization as mtq
    import numpy as np
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .config import ADAPTER_FILENAME, load_and_validate_adapter_config, validate_config
    from .model import _load_config

    load_and_validate_adapter_config(Path(adapter_dir) / "adapter_config.json")
    cfg = validate_config(_load_config(Path(base_dir)))
    adapter_path = Path(adapter_dir) / ADAPTER_FILENAME
    index = json.loads((Path(base_dir) / "model.safetensors.index.json").read_text("utf-8"))
    shard = Path(base_dir) / index["weight_map"]["model.norm.weight"]
    with safe_open(str(shard), framework="pt") as reader:
        final_norm = reader.get_tensor("model.norm.weight").float().numpy()
    with safe_open(str(adapter_path), framework="pt") as reader:
        # The family loader stores the adapter as bf16, so the key uses the bf16 values.
        adapter_tensor = (
            reader.get_tensor("model.layers.0.self_attn.q_proj.lora_A.weight")
            .to(torch.bfloat16)
            .float()
            .numpy()
        )
    key = scale_key(cfg, final_norm, adapter_tensor)

    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
    rows = [json.loads(line) for line in prompts.read_text(encoding="utf-8").splitlines() if line]
    model = (
        AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, trust_remote_code=True)
        .cuda()
        .eval()
    )
    holder = _add_conditional_lora(model, adapter_path, cfg.lora_rank, cfg.lora_scale)
    limit = min(max_tokens, cfg.max_position_embeddings) - _DRAFT_ROWS

    def forward_loop(calibration_model) -> None:
        """Feed every calibration sample as verifier rows plus two draft blocks."""
        rng = np.random.default_rng(0)
        with torch.no_grad():
            for row in rows:
                ids = tokenizer(
                    render_prompt(tokenizer, row),
                    truncation=True,
                    max_length=limit,
                    add_special_tokens=False,
                ).input_ids
                noise = [int(x) for x in rng.integers(1, cfg.vocab_size, _DRAFT_ROWS)]
                for tokens, mask in draft_samples(ids, noise):
                    holder[0] = torch.tensor(mask, device="cuda").view(1, -1, 1)
                    calibration_model(torch.tensor([tokens], device="cuda"))

    model = mtq.quantize(model, _without_lora_quantizers(mtq.FP8_DEFAULT_CFG), forward_loop)

    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        match = _PROJECTION_NAME.search(name)
        if match is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is None or not float(amax) > 0:
            raise RuntimeError(f"{name} has no calibrated activation amax")
        scales[f"layer.{match.group(1)}.{_WEIGHT_STEM[match.group(2)]}"] = (
            float(amax) / FP8_E4M3_MAX
        )
    expected = cfg.num_hidden_layers * len(PROJECTIONS)
    if len(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {expected}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    entry, excluded = recipe_scales(scales)
    for name in excluded:
        print(f"leaving {name} unquantized: input scale {scales[name]:.4g} is a massive activation")
    table[key] = entry
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    kept = sum(value is not None for value in entry.values())
    print(f"wrote {kept} scales and {len(entry) - kept} null entries for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--per-split", type=int, default=96)
    fetch.add_argument("--news", type=int, default=128)
    fetch.add_argument(
        "--start", type=int, default=0, help="first row offset (held-out sets start later)"
    )
    run = commands.add_parser("calibrate")
    run.add_argument("--base-dir", type=Path, required=True)
    run.add_argument("--adapter-dir", type=Path, required=True)
    run.add_argument("--prompts", type=Path, required=True)
    run.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_prompts(args.out, args.per_split, args.news, args.start)
    else:
        calibrate(args.base_dir, args.adapter_dir, args.prompts, args.max_tokens)


if __name__ == "__main__":
    main()
