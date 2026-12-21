# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of a RoFormer masked-LM checkpoint.

Not used when building an engine. Run it once per model and commit the updated
``fp8_activation_scales.json``::

    python -m families.roformer.calibrate_fp8_scales --model-dir <checkpoint with tokenizer/>

It reads the held-out SMILES file of the PeptideCLM authors
(``aaronfeller/peptideclm-2-pretraining-data``, ``test/mixed.parquet``, pinned revision:
peptides, lipids and small molecules), shuffles the rows with a fixed seed and takes the
first ``--sequences`` of them. Each one is tokenized with the reference SMILES Pair Encoding
tokenizer, framed as ``[CLS] ... [SEP]``, cut to the engine length, has 15% of its body
tokens replaced by ``[MASK]`` (as in masked-LM use) and is padded to the engine length with
the attention mask the runtime builds, so the padding rows the engine computes are seen
too. ``--unmasked`` more rows go through without masks. The model runs in PyTorch
(transformers, float32, no TF32), and a forward pre-hook records ``max(abs(input))`` of
every quantized projection; the stored scale is that maximum / 448 (the ModelOpt
``max`` statistic). Rows past ``--sequences + --unmasked`` of the shuffle are free for
evaluation. Needs network access, a GPU, ``transformers`` and the family
``requirements.txt`` (SmilesPE).

A projection whose input scale is more than 20 times the median of the same projection kind
has a massive activation and is stored as ``null``: the build leaves it float32 on purpose.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    module_names,
    projection_name,
    scale_key,
)

_DATASET = "aaronfeller/peptideclm-2-pretraining-data"
_DATASET_FILE = "test/mixed.parquet"
_DATASET_REVISION = "d9c59cfdc276467aed0da7fce67e352c13f7a9d8"
_SEED = 0
_MASK_SEED = 1
_MASK_FRACTION = 0.15
_ENGINE_LENGTH = 128
_OUTLIER_RATIO = 20.0
_KIND = re.compile(r"^layer\.\d+\.")


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace a scale above 20x the median of its projection kind by ``None``.

    Returns the table and the sorted names of the projections left float32.
    """
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(_KIND.sub("", name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    for name, value in scales.items():
        table[name] = None if value > _OUTLIER_RATIO * median[_KIND.sub("", name)] else value
    return table, sorted(name for name, value in table.items() if value is None)


def frame(ids: list[int], length: int, sep_id: int) -> list[int]:
    """Cut a framed ``[CLS] ... [SEP]`` sequence to ``length`` tokens, keeping the final ``[SEP]``."""
    return ids if len(ids) <= length else ids[: length - 1] + [sep_id]


def mask_body(ids: list[int], mask_id: int, rng: random.Random) -> list[int]:
    """Replace 15% (at least one) of the body tokens (not ``[CLS]``/``[SEP]``) by ``[MASK]``."""
    body = list(range(1, len(ids) - 1))
    if not body:
        return list(ids)
    count = max(1, round(_MASK_FRACTION * len(body)))
    masked = list(ids)
    for index in rng.sample(body, min(count, len(body))):
        masked[index] = mask_id
    return masked


def calibration_smiles(count: int) -> list[str]:
    """The first ``count`` SMILES strings of the pinned held-out file after a seeded shuffle."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(_DATASET, _DATASET_FILE, repo_type="dataset", revision=_DATASET_REVISION)
    smiles = pq.read_table(path, columns=["smiles"]).column("smiles").to_pylist()
    order = list(range(len(smiles)))
    random.Random(_SEED).shuffle(order)
    return [smiles[index] for index in order[:count]]


def calibrate(model_dir: Path, sequences: int, unmasked: int) -> None:
    """Record the projection input maxima and store the scales under the model-config key."""
    import torch
    from transformers import RoFormerConfig, RoFormerForMaskedLM

    from .checkpoint import _open_torch_checkpoint, load_config, load_weights
    from .tests.reference_tokenizer import SMILES_SPE_Tokenizer

    model_dir = Path(model_dir)
    config = load_config(model_dir)
    key = scale_key(config, load_weights(model_dir, config))
    tokenizer = SMILES_SPE_Tokenizer(
        model_dir / "tokenizer" / "new_vocab.txt", model_dir / "tokenizer" / "new_splits.txt"
    )
    hf_config = RoFormerConfig(
        vocab_size=config.vocab_size,
        embedding_size=config.embedding_size,
        hidden_size=config.hidden_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        intermediate_size=config.intermediate_size,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        max_position_embeddings=config.max_position_embeddings,
        type_vocab_size=config.type_vocab_size,
        layer_norm_eps=config.layer_norm_eps,
        pad_token_id=config.pad_token_id,
        rotary_value=config.rotary_value,
        tie_word_embeddings=config.tie_word_embeddings,
        attn_implementation="eager",
    )
    model = RoFormerForMaskedLM.from_pretrained(
        None,
        config=hf_config,
        state_dict=_open_torch_checkpoint(model_dir, config),
        dtype=torch.float32,
    )
    model = model.cuda().eval()
    torch.backends.cuda.matmul.allow_tf32 = False

    amax: dict[str, float] = {}

    def hook(name):
        def record(module, inputs):
            amax[name] = max(amax.get(name, 0.0), float(inputs[0].detach().abs().max()))

        return record

    for module_name, module in model.named_modules():
        name = projection_name(module_name)
        if name is not None and isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(hook(name))

    rng = random.Random(_MASK_SEED)
    rows = calibration_smiles(sequences + unmasked)
    pad = config.pad_token_id
    with torch.inference_mode():
        for index, smiles in enumerate(rows):
            ids = frame(tokenizer.encode(smiles), _ENGINE_LENGTH, tokenizer.sep_token_id)
            if index < sequences:
                ids = mask_body(ids, tokenizer.mask_token_id, rng)
            padded = ids + [pad] * (_ENGINE_LENGTH - len(ids))
            mask = [int(token != pad) for token in padded]
            model(
                input_ids=torch.tensor([padded], device="cuda"),
                attention_mask=torch.tensor([mask], device="cuda"),
            )

    expected = set(module_names(config.num_hidden_layers))
    if set(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {len(expected)}")
    table, excluded = split_outlier_scales(
        {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    )
    for name in excluded:
        print(f"leaving {name} float32: massive activation")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    order = {name: index for index, name in enumerate(module_names(config.num_hidden_layers))}
    stored[key] = dict(sorted(table.items(), key=lambda item: order[item[0]]))
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table) - len(excluded)} scales ({len(excluded)} null) for {key!r} to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sequences", type=int, default=512)
    parser.add_argument("--unmasked", type=int, default=64)
    args = parser.parse_args(argv)
    calibrate(args.model_dir, args.sequences, args.unmasked)


if __name__ == "__main__":
    main()
