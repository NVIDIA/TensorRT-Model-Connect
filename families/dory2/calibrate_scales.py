# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the Dory2.0 decoder.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.dory2.calibrate_scales --model-dir <checkpoint> --prompts <jsonl>

Each JSONL line holds ``text``. The original checkpoint runs in PyTorch (BF16,
the family's independent reference ``tests/pytorch_reference.py``, as in the
E2E test) over the first ``--max-tokens`` tokens of each sample, with the
recurrent loop count cycling over ``1..n_recurrent_loops`` so the scales of the
shared recurrent block cover every loop and loop count. Every quantized
projection records ``max(|input|)`` (the statistic of ModelOpt max
calibration). The file stores ``amax / 448`` per projection; a scale more than
20 times the median of its kind is stored as ``null`` (that projection stays
BF16).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    scale_names,
)


OUTLIER_RATIO = 20.0


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None.

    A kind is the projection within its layer type: the ``q_proj`` of attention
    layers and the ``q_proj`` of Gated DeltaProduct layers (which have a
    ``z_proj``) are separate kinds.
    """
    result: dict[str, float | None] = dict(scales)
    kinds: dict[tuple[bool, str], dict[str, float]] = {}
    for name, value in scales.items():
        mixer, stem = name.rsplit(".", 1)
        kinds.setdefault((f"{mixer}.z_proj" in scales, stem), {})[name] = value
    for kind in kinds.values():
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def loop_counts(samples: int, max_loops: int) -> list[int]:
    """The recurrent loop count of each calibration sample: ``1..max_loops`` in turn."""
    return [index % max_loops + 1 for index in range(samples)]


def record_scales(reference, token_lists: list[list[int]]) -> dict[str, float]:
    """``amax(input) / 448`` of every quantized projection of ``reference`` over ``token_lists``.

    ``reference`` is a ``Dory2PyTorchReference``; its module-level ``_linear`` is
    wrapped while the samples run, and each weight tensor is mapped back to its
    checkpoint module name.
    """
    import torch

    from .config import Dory2Config
    from .tests import pytorch_reference

    cfg = Dory2Config.from_dict(reference.cfg)
    expected = set(scale_names(cfg))
    modules = {
        id(tensor): name.removesuffix(".weight")
        for name, tensor in reference.weights.items()
        if name.removesuffix(".weight") in expected
    }
    amax: dict[str, float] = {}
    original = pytorch_reference._linear

    def recording_linear(x, w, b=None):
        name = modules.get(id(w))
        if name is not None:
            value = float(x.detach().abs().amax().float())
            amax[name] = max(amax.get(name, 0.0), value)
        return original(x, w, b)

    pytorch_reference._linear = recording_linear
    try:
        with torch.inference_mode():
            for ids, loops in zip(
                token_lists, loop_counts(len(token_lists), cfg.n_recurrent_loops)
            ):
                reference.forward_logits(ids, reference.init_caches(loops), loops)
    finally:
        pytorch_reference._linear = original
    if set(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {len(expected)}")
    return {name: value / FP8_E4M3_MAX for name, value in amax.items()}


def calibrate(
    model_dir: Path, samples: list[dict], max_tokens: int, out: Path | None = None
) -> tuple[dict, dict]:
    """Record the activation amax of every quantized projection; return the entry and raw scales."""
    from .config import Dory2Config, read_json
    from .quantization import final_norm_head, scale_key
    from .tests.pytorch_reference import Dory2PyTorchReference

    cfg = Dory2Config.from_dict(read_json(model_dir / "config.json"))
    reference = Dory2PyTorchReference(model_dir, device="cuda")
    token_lists = [
        reference.tokenizer.encode(sample["text"], add_special_tokens=False).ids[:max_tokens]
        for sample in samples
    ]
    scales = record_scales(reference, [ids for ids in token_lists if ids])
    norm = reference.weights["model.norm_f.weight"].float().cpu().numpy()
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
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSONL with text per line")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=256, help="Use the first N samples")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.prompts.read_text().splitlines() if line]
    entry, _ = calibrate(args.model_dir, samples[: args.limit], args.max_tokens, args.out)
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
