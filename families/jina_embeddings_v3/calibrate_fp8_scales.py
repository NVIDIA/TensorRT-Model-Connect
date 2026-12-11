# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of a Jina embeddings v3 checkpoint.

Not used when building an engine. Run once per supported model config on a GPU and commit
the updated ``fp8_activation_scales.json``::

    python -m families.jina_embeddings_v3.calibrate_fp8_scales --model-dir <original checkpoint>

The tool runs the float32 Hugging Face ``JinaEmbeddingsV3Model`` with its two retrieval
adapters (``peft``) over the calibration text and records ``max(abs(input)) / 448`` of every
quantized projection with forward pre-hooks (the statistic of ModelOpt ``FP8_DEFAULT_CFG``
max calibration). Hugging Face splits the fused ``Wqkv`` into ``q_proj``, ``k_proj`` and
``v_proj``; the three read one input and share one scale.

Calibration text (pinned dataset revision): the first 256 articles of the ``cnn_dailymail``
3.0.0 train split (up to 1024 tokens) through the passage adapter, their highlights through
the query adapter, and the first 64 articles without an adapter. The text is disjoint from
the SciFact and WikiText-2 sets used to measure the quality.

A projection whose scale is more than 20 times the median of the same projection in the
other layers has a massive activation: it is stored as ``null`` and stays fp16.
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
    PROJECTIONS,
    projection_name,
    scale_key,
)

CNN = ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d")
CNN_FILE = "3.0.0/train-00000-of-00003.parquet"
ARTICLES, DEFAULT_ARTICLES, MAX_TOKENS = 256, 64, 1024
ADAPTERS = ("retrieval_query", "retrieval_passage")
# Hugging Face module -> scale-file projection.
HF_PROJECTIONS = {
    "self_attn.q_proj": "mixer.Wqkv",
    "self_attn.k_proj": "mixer.Wqkv",
    "self_attn.v_proj": "mixer.Wqkv",
    "mlp.fc1": "mlp.fc1",
    "mlp.fc2": "mlp.fc2",
}
OUTLIER_RATIO = 20.0
_PROJECTION_NAME = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(" + "|".join(re.escape(p) for p in HF_PROJECTIONS) + r")$"
)


def module_projection(module_name: str) -> str | None:
    """Scale-file name (``layers.N.<projection>``) of a Hugging Face module, or ``None``."""
    match = _PROJECTION_NAME.search(module_name)
    if match is None:
        return None
    return projection_name(int(match.group(1)), HF_PROJECTIONS[match.group(2)])


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """Split off the projections whose scale is above 20 times the median of their kind."""
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(name.split(".", 2)[2], []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    kept, excluded = {}, []
    for name, value in scales.items():
        if value > OUTLIER_RATIO * median[name.split(".", 2)[2]]:
            excluded.append(name)
        else:
            kept[name] = value
    return kept, sorted(excluded)


def calibration_texts() -> list[tuple[str | None, str]]:
    """(adapter, text) pairs; ``None`` runs the model without an adapter."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(CNN[0], CNN_FILE, revision=CNN[1], repo_type="dataset")
    table = pq.read_table(path, columns=["article", "highlights"])
    articles = [str(a) for a in table.column("article").to_pylist()[:ARTICLES]]
    highlights = [str(h) for h in table.column("highlights").to_pylist()[:ARTICLES]]
    return (
        [("retrieval_passage", text) for text in articles]
        + [("retrieval_query", text) for text in highlights]
        + [(None, text) for text in articles[:DEFAULT_ARTICLES]]
    )


def calibrate(model_dir: Path) -> None:
    """Record the input amax of every projection and store the scales under the config key."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    key = scale_key(config)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    ).cuda()
    for name in ADAPTERS:
        model.load_adapter(str(model_dir / name), adapter_name=name)
    model.eval()
    amax: dict[str, float] = {}

    def hook(name):
        def record(module, inputs):
            value = float(inputs[0].detach().abs().max())
            amax[name] = max(amax.get(name, 0.0), value)

        return record

    for module_name, module in model.named_modules():
        name = module_projection(module_name)
        if name is not None:
            module.register_forward_pre_hook(hook(name))
    with torch.inference_mode():
        for adapter, text in calibration_texts():
            if adapter is None:
                model.disable_adapters()
            else:
                model.enable_adapters()
                model.set_adapter(adapter)
            ids = tokenizer(text, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
            model(**ids.to("cuda"))
    expected = config["num_hidden_layers"] * len(PROJECTIONS)
    if len(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {expected}")
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    kept, excluded = split_outlier_scales(scales)
    for name in excluded:
        print(f"leaving {name} in fp16: input scale {scales[name]:.4g} is a massive activation")
    entries = {**kept, **dict.fromkeys(excluded)}
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(entries.items(), key=_order))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(kept)} scales and {len(excluded)} fp16 entries for {key!r} to {path}")


def _order(item: tuple[str, object]) -> tuple[int, int]:
    _, layer, projection = item[0].split(".", 2)
    return int(layer), PROJECTIONS.index(projection)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    calibrate(parser.parse_args(argv).model_dir)


if __name__ == "__main__":
    main()
