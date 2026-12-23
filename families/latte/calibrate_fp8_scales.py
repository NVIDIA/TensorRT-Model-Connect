# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the Latte T5 text encoder.

Not used when building an engine. Calibrate a checkpoint and commit the updated
``fp8_activation_scales.json``::

    python -m families.latte.calibrate_fp8_scales --model-dir <diffusers Latte-1 checkpoint>

The tool loads the pipeline in PyTorch (fp32) and encodes the first ``--prompts`` prompts
(128) of the evaluation split of the ``Gustavosta/Stable-Diffusion-Prompts`` dataset (the
default calibration set of the ModelOpt diffusers example) plus the empty negative prompt, as
the pipeline does (120 tokens, ``clean_caption=False``), while forward pre-hooks record the
maximum absolute input of every projection in ``quantization.T5_PROJECTIONS`` (the statistic
of ModelOpt ``FP8_DEFAULT_CFG`` max calibration). It stores ``amax / 448`` under the
checkpoint key (``quantization.t5_scale_key``). A projection whose scale is more than 20 times
the median of the same projection in the other blocks is stored as ``null`` and stays
unquantized. It needs a GPU and the pipeline requirements (``diffusers``, ``pyarrow``).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    T5_PROJECTIONS,
    t5_projection_names,
    t5_scale_key,
)

_OUTLIER_RATIO = 20.0
PROMPT_DATASET = "Gustavosta/Stable-Diffusion-Prompts"
PROMPT_DATASET_REVISION = "d816d4a05cb89bde39dd99284c459801e1e7e69a"
PROMPT_DATASET_FILE = "data/eval.parquet"

_PROJECTION_NAME = re.compile(
    r"^encoder\.block\.\d+\.(?:" + "|".join(re.escape(stem) for stem in T5_PROJECTIONS) + r")$"
)
_BLOCK_STEM = re.compile(r"^encoder\.block\.\d+\.(.+)$")


def weight_name(module_name: str) -> str | None:
    """Engine name of a T5 encoder module path (the same path), or None when not quantized."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace a scale above 20x the median of the same projection by ``None``."""

    def stem(name: str) -> str:
        match = _BLOCK_STEM.match(name)
        if match is None:
            raise ValueError(f"not a T5 block projection name: {name}")
        return match.group(1)

    by_stem: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_stem.setdefault(stem(name), []).append(value)
    median = {key: statistics.median(values) for key, values in by_stem.items()}
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median[stem(name)]:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def checkpoint_key(model_dir: Path) -> str:
    """The scale-file key the build computes for this checkpoint."""
    from .checkpoint import TEXT_ENCODER, Weights
    from .text_encoder_builder import expected_text_encoder_tensors

    config = SimpleNamespace(
        **TEXT_ENCODER,
        num_buckets=TEXT_ENCODER["relative_attention_num_buckets"],
    )
    with ExitStack() as stack:
        weights = Weights(stack, model_dir / "text_encoder", expected_text_encoder_tensors(config))
        return t5_scale_key(config.d_model, config.num_layers, config.d_ff, weights)


def load_prompts(count: int) -> list[str]:
    """The first ``count`` prompts of the pinned calibration dataset."""
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        PROMPT_DATASET,
        PROMPT_DATASET_FILE,
        repo_type="dataset",
        revision=PROMPT_DATASET_REVISION,
    )
    texts = [str(text).strip() for text in parquet.read_table(path).column("Prompt").to_pylist()]
    texts = [text for text in texts if text]
    if len(texts) < count:
        raise ValueError(f"{PROMPT_DATASET} has {len(texts)} prompts, fewer than {count}")
    return texts[:count]


def calibrate(model_dir: Path, prompts: int) -> None:
    """Record the projection input maxima over the prompts and store the scales under the key."""
    import torch
    from diffusers import LattePipeline

    key = checkpoint_key(model_dir)
    num_layers = 24
    pipe = LattePipeline.from_pretrained(
        model_dir, torch_dtype=torch.float32, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    texts = load_prompts(prompts)
    amax: dict[str, float] = {}
    hooks = []
    for name, module in pipe.text_encoder.named_modules():
        internal = weight_name(name)
        if internal is None:
            continue

        def record(_module, inputs, internal=internal):
            value = float(inputs[0].detach().abs().amax())
            amax[internal] = max(amax.get(internal, 0.0), value)

        hooks.append(module.register_forward_pre_hook(record))
    with torch.no_grad():
        for text in texts:
            pipe.encode_prompt(
                text,
                do_classifier_free_guidance=True,
                negative_prompt="",
                device="cuda",
                clean_caption=False,
                mask_feature=True,
            )
    for hook in hooks:
        hook.remove()
    print(f"encoded {len(texts)} prompts and the empty negative prompt", flush=True)
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items() if value > 0}
    missing = sorted(set(t5_projection_names(num_layers)) - set(scales))
    if missing:
        raise RuntimeError(f"calibration missed {len(missing)} projections, e.g. {missing[:3]}")
    store(key, scales)


def store(key: str, scales: dict[str, float]) -> None:
    """Apply the outlier rule and write the table under ``key`` in the committed scale file."""
    table, excluded = split_outlier_scales(scales)
    if excluded:
        print(f"massive activations, left unquantized (null): {excluded}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = dict(sorted(table.items()))
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table)} scales ({len(excluded)} null) for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the calibration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=128)
    args = parser.parse_args()
    calibrate(args.model_dir, args.prompts)


if __name__ == "__main__":
    main()
