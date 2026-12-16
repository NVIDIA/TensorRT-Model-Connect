# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the PixArt T5 text encoder.

Not used when building an engine. Calibrate a checkpoint and commit the updated
``fp8_activation_scales.json``::

    python -m families.pixart.calibrate_fp8_scales \\
        --model-dir <diffusers PixArt-Sigma checkpoint>

The tool loads the pipeline in PyTorch (fp32), wraps the text encoder with ModelOpt
``FP8_DEFAULT_CFG`` and encodes the first ``--prompts`` prompts (128) of the evaluation split
of the ``Gustavosta/Stable-Diffusion-Prompts`` dataset (the default calibration set of the
ModelOpt diffusers example) plus the empty negative prompt, as the pipeline does, while the
input quantizers record their maxima. It stores ``input_quantizer.amax / 448`` of every
projection in ``quantization.T5_PROJECTIONS`` under the checkpoint key
(``quantization.t5_scale_key``). A projection whose scale is more than 20 times the median of
the same projection in the other blocks is stored as ``null`` and stays unquantized. The
evaluation prompts of the pull request are not in the dataset. It needs a GPU and the pipeline
requirements (``diffusers``, ``nvidia-modelopt``, ``pyarrow``).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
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
_MAX_SEQUENCE_LENGTH = 300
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


def checkpoint_key(model_dir: Path) -> tuple[str, SimpleNamespace]:
    """The scale-file key the build computes for this checkpoint, and its config numbers."""
    from .checkpoint_mapper import _load_tensor, _open_safetensors

    encoder = model_dir / "text_encoder"
    raw = json.loads((encoder / "config.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(
        d_model=int(raw["d_model"]), num_layers=int(raw["num_layers"]), d_ff=int(raw["d_ff"])
    )
    readers = _open_safetensors(encoder)
    names = (
        "encoder.block.0.layer.0.SelfAttention.q.weight",
        "encoder.block.0.layer.1.DenseReluDense.wo.weight",
    )
    weights = {name: _load_tensor(readers, name) for name in names}
    return t5_scale_key(cfg.d_model, cfg.num_layers, cfg.d_ff, weights), cfg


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
    """Run ModelOpt FP8 calibration over the prompts and store the scales under the key."""
    import modelopt.torch.quantization as mtq
    import torch
    from diffusers import PixArtSigmaPipeline

    key, cfg = checkpoint_key(model_dir)
    pipe = PixArtSigmaPipeline.from_pretrained(model_dir, torch_dtype=torch.float32).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    texts = load_prompts(prompts)

    def forward_loop(_encoder) -> None:
        """Encode every prompt and the empty negative prompt, as the pipeline does."""
        with torch.no_grad():
            for text in texts:
                pipe.encode_prompt(
                    text,
                    do_classifier_free_guidance=True,
                    negative_prompt="",
                    device="cuda",
                    clean_caption=False,
                    max_sequence_length=_MAX_SEQUENCE_LENGTH,
                )
        print(f"encoded {len(texts)} prompts", flush=True)

    pipe.text_encoder = mtq.quantize(pipe.text_encoder, mtq.FP8_DEFAULT_CFG, forward_loop)
    scales: dict[str, float] = {}
    for name, module in pipe.text_encoder.named_modules():
        internal = weight_name(name)
        if internal is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[internal] = float(amax) / FP8_E4M3_MAX
    missing = sorted(set(t5_projection_names(cfg.num_layers)) - set(scales))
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
