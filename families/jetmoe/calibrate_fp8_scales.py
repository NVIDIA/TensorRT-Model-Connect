# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the activation scales of the JetMoE FP8 build.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.jetmoe.calibrate_fp8_scales calibrate --model-dir <BF16 JetMoE checkpoint>

The text is the training split of WikiText-2 (``Salesforce/wikitext``, ``wikitext-2-raw-v1``
at ``DATASET_REVISION``). ``--samples`` windows of ``--length`` tokens, the BOS token followed
by ``--length - 1`` tokens evenly spaced over the tokenized text, run through the
Transformers FP32 model. ``calibrate`` records ``max(abs(input))`` of every recipe projection
of every decoder layer (the ModelOpt ``FP8_DEFAULT_CFG`` max statistic; ModelOpt does not wrap
the JetMoE expert modules, so forward hooks take it) and stores ``max / 448`` under the
model-config key (see ``quantization.scale_key``). A projection whose scale is more than
``OUTLIER_RATIO`` times the median of its kind is stored as ``null`` and stays BF16.
Reading the text needs ``pyarrow``; calibration needs a GPU with room for the FP32 model.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LAYER_PROJECTIONS,
    OUTLIER_RATIO,
    projections,
    scale_key,
)

DATASET = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
_PROJECTION_NAME = re.compile(r"^model\.layers\.\d+\.mlp\.input_linear$")
# The original release predates Transformers' config field names.
_RENAMED_FIELDS = (
    ("ffn_hidden_size", "intermediate_size"),
    ("n_positions", "max_position_embeddings"),
    ("moe_num_experts", "num_local_experts"),
    ("moe_top_k", "num_experts_per_tok"),
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of a Transformers module path, or None when it is not a projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def windows(token_ids, samples: int, length: int, bos: int) -> list:
    """``samples`` windows: ``bos`` then ``length - 1`` tokens evenly spaced over ``token_ids``."""
    import numpy as np

    body = length - 1
    if len(token_ids) < body:
        raise ValueError(f"calibration text has {len(token_ids)} tokens, fewer than {body}")
    starts = np.linspace(0, len(token_ids) - body, samples).astype(int)
    return [[bos, *(int(token) for token in token_ids[start : start + body])] for start in starts]


def load_text(split: str = "train") -> str:
    """The raw WikiText-2 text of ``split``."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(
            DATASET,
            repo_type="dataset",
            revision=DATASET_REVISION,
            allow_patterns=["wikitext-2-raw-v1/*"],
        )
    )
    files = sorted((root / "wikitext-2-raw-v1").glob(f"{split}-*.parquet"))
    if not files:
        raise RuntimeError(f"{DATASET} has no wikitext-2-raw-v1 {split} split")
    return "".join(
        text for path in files for text in pq.read_table(path).column("text").to_pylist()
    )


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Set the scale of each projection above ``OUTLIER_RATIO`` x its kind's median to None."""
    marked: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        pattern = re.compile(rf"model\.layers\.\d+\.{re.escape(stem)}")
        kind = {name: value for name, value in scales.items() if pattern.fullmatch(name)}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def calibrate(model_dir: Path, samples: int, length: int) -> None:
    """Record the input maximum of every recipe projection and store the scales."""
    import torch
    from tokenizers import Tokenizer
    from transformers import JetMoeConfig, JetMoeForCausalLM

    from .config import read_config, read_json

    raw = read_json(model_dir / "config.json")
    config = read_config(raw, None)
    key = scale_key(config)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    token_ids = tokenizer.encode(load_text("train"), add_special_tokens=False).ids
    batches = windows(token_ids, samples, length, config.bos_token_id)
    renamed = dict(raw)
    for old, new in _RENAMED_FIELDS:
        if old in renamed:
            renamed[new] = renamed.pop(old)
    renamed.pop("num_attention_heads", None)
    model = (
        JetMoeForCausalLM.from_pretrained(
            str(model_dir),
            config=JetMoeConfig(**renamed),
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .cuda()
        .eval()
    )
    maxima: dict[str, float] = {}

    def record(name):
        def hook(_module, inputs):
            value = float(inputs[0].detach().abs().max()) if inputs[0].numel() else 0.0
            maxima[name] = max(maxima.get(name, 0.0), value)

        return hook

    handles = [
        module.register_forward_pre_hook(record(internal))
        for name, module in model.named_modules()
        if (internal := projection_name(name)) is not None
    ]
    with torch.no_grad():
        for ids in batches:
            model(torch.as_tensor(ids, dtype=torch.long)[None].cuda())
    for handle in handles:
        handle.remove()
    scales = {name: value / FP8_E4M3_MAX for name, value in maxima.items() if value > 0}
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    expected = set(projections(config))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} projections")
    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"outliers left BF16 (> {OUTLIER_RATIO}x median of their kind): {outliers}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} from {len(batches)} windows to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--samples", type=int, default=256)
    run.add_argument("--length", type=int, default=256)
    args = parser.parse_args()
    calibrate(args.model_dir, args.samples, args.length)


if __name__ == "__main__":
    main()
