# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a CLAP text-encoder model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.clap.calibrate_fp8_scales fetch --out captions
    python -m families.clap.calibrate_fp8_scales calibrate \
        --model-dir <original CLAP checkpoint> --captions captions

``fetch`` reads the AudioCaps captions of the ungated ``d0rj/audiocaps`` dataset and
writes the validation captions as the calibration set (``calib.txt``) and the test
captions as the held-out evaluation set (``eval.txt``), one caption per line.
``calibrate`` loads the model in PyTorch and runs ModelOpt ``FP8_DEFAULT_CFG`` (max
calibration) while the text tower embeds the first ``--calib-captions`` calibration
captions padded to ``--length`` tokens (128, the default profile), and stores
``input_quantizer.amax / 448`` for every quantized projection under the model config key
(see ``quantization.scale_key``). A projection whose scale is above 20 times the median of
its kind is stored as ``null`` and stays in the work precision. ``fetch`` needs network
access; ``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LAYER_PREFIX,
    LAYER_PROJECTIONS,
    OUTLIER_RATIO,
    projections,
    scale_key,
)

_DATASET = "d0rj/audiocaps"
_SPLITS = {"calib": "validation", "eval": "test"}
_PROJECTION_NAME = re.compile(
    r"^text_model\.encoder\.layer\.\d+\.(?:"
    + "|".join(re.escape(stem) for stem in LAYER_PROJECTIONS)
    + r")$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantizable projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def fetch_captions(out: Path) -> None:
    """Write the validation (calibration) and test (evaluation) captions, one per line."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    out.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files(_DATASET, repo_type="dataset")
    for name, split in _SPLITS.items():
        shards = sorted(
            f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet")
        )
        captions = []
        for shard in shards:
            table = pq.read_table(hf_hub_download(_DATASET, shard, repo_type="dataset"))
            captions.extend(
                str(text).replace("\n", " ").strip() for text in table["caption"].to_pylist()
            )
        (out / f"{name}.txt").write_text("\n".join(captions) + "\n", encoding="utf-8")
        print(f"wrote {len(captions)} {split} captions to {out / f'{name}.txt'}")


def _fp8_config(mtq) -> dict:
    """``FP8_DEFAULT_CFG`` with the transformer projections switched on explicitly.

    Later entries override earlier ones, so the enable entries go last. Newer ModelOpt
    versions keep the entries in a list, older ones in a dict keyed by quantizer pattern.
    """
    config = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    for kind in ("input_quantizer", "weight_quantizer"):
        pattern = f"*{LAYER_PREFIX}.*.{kind}"
        if isinstance(config["quant_cfg"], list):
            config["quant_cfg"].append({"quantizer_name": pattern, "enable": True})
        else:
            config["quant_cfg"][pattern] = {"enable": True}
    return config


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace scales above ``OUTLIER_RATIO`` x the median of their kind (stem) by None."""
    result: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith(f".{stem}")}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def calibrate(model_dir: Path, captions: Path, calib_captions: int, length: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoTokenizer, ClapConfig, ClapModel

    cfg = ClapConfig.from_pretrained(str(model_dir)).text_config.to_dict()
    key = scale_key(cfg)
    texts = (captions / "calib.txt").read_text(encoding="utf-8").splitlines()[:calib_captions]
    if not texts:
        raise RuntimeError(f"no captions in {captions}; run the fetch command first")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = ClapModel.from_pretrained(str(model_dir), dtype=torch.float32).cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Embed every calibration caption once."""
        with torch.no_grad():
            for start in range(0, len(texts), 64):
                tokens = tokenizer(
                    texts[start : start + 64],
                    padding="max_length",
                    max_length=length,
                    truncation=True,
                    return_tensors="pt",
                )
                calibration_model.get_text_features(
                    input_ids=tokens["input_ids"].cuda(),
                    attention_mask=tokens["attention_mask"].cuda(),
                )

    model = mtq.quantize(model, _fp8_config(mtq), forward_loop)

    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        internal = projection_name(name)
        if internal is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[internal] = float(amax) / FP8_E4M3_MAX
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    expected = set(projections(cfg))
    if set(scales) != expected:
        raise RuntimeError(
            f"calibration missed {len(expected - set(scales))} projections "
            f"(first: {sorted(expected - set(scales))[:3]})"
        )
    table_scales = mark_outliers(scales)
    outliers = sorted(name for name, value in table_scales.items() if value is None)
    print(f"outlier projections stored as null ({len(outliers)}): {outliers}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(table_scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table_scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--captions", type=Path, required=True)
    run.add_argument("--calib-captions", type=int, default=1024)
    run.add_argument("--length", type=int, default=128)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_captions(args.out)
    else:
        calibrate(args.model_dir, args.captions, args.calib_captions, args.length)


if __name__ == "__main__":
    main()
