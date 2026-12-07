# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a ViLT VQA model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.vilt.calibrate_fp8_scales fetch --out vqa
    python -m families.vilt.calibrate_fp8_scales calibrate \
        --model-dir <original ViLT VQA checkpoint> --data vqa

``fetch`` reads the first VQAv2 validation shard of the ungated ``lmms-lab/VQAv2``
dataset and writes the rows with an even index as the calibration set and the rows with
an odd index as the held-out evaluation set (``calib_NNNNN.jpg`` / ``eval_NNNNN.jpg``
plus ``questions.json`` with each question and its ten human answers). ``calibrate``
loads the model in PyTorch and runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) while
the model answers the first ``--calib-questions`` calibration questions (processor resize,
question padded to the 40-token profile), and stores ``input_quantizer.amax / 448`` for
every quantized projection under the model config key (see ``quantization.scale_key``). A
projection whose scale is above 20 times the median of its kind is stored as ``null`` and
stays in the work precision. ``fetch`` needs network access; ``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import copy
import io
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

_DATASET = "lmms-lab/VQAv2"
_SHARD = "data/validation-00000-of-00068.parquet"
_PROJECTION_NAME = re.compile(
    r"^vilt\.encoder\.layer\.\d+\.(?:"
    + "|".join(re.escape(stem) for stem in LAYER_PROJECTIONS)
    + r")$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantizable projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def split_of(index: int) -> str:
    """``calib`` for an even row of the shard, ``eval`` for an odd one."""
    return "calib" if index % 2 == 0 else "eval"


def fetch_questions(out: Path) -> None:
    """Write the images, questions and answers of the first validation shard."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(hf_hub_download(_DATASET, _SHARD, repo_type="dataset"))
    questions = {}
    for index, row in enumerate(table.to_pylist()):
        stem = f"{split_of(index)}_{index:05d}"
        Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(out / f"{stem}.jpg")
        answers = [
            entry["answer"] if isinstance(entry, dict) else entry for entry in row["answers"]
        ]
        questions[stem] = {"question": row["question"], "answers": answers}
    (out / "questions.json").write_text(json.dumps(questions, indent=1), encoding="utf-8")
    print(f"wrote {len(questions)} questions to {out}")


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


def calibrate(model_dir: Path, data: Path, calib_questions: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from PIL import Image
    from transformers import ViltForQuestionAnswering, ViltProcessor

    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    key = scale_key(cfg)
    questions = json.loads((data / "questions.json").read_text(encoding="utf-8"))
    stems = sorted(stem for stem in questions if stem.startswith("calib_"))[:calib_questions]
    if not stems:
        raise RuntimeError(f"no calibration questions in {data}; run the fetch command first")
    processor = ViltProcessor.from_pretrained(str(model_dir))
    model = ViltForQuestionAnswering.from_pretrained(str(model_dir), dtype=torch.float32)
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Answer every calibration question once."""
        with torch.no_grad():
            for stem in stems:
                inputs = processor(
                    images=Image.open(data / f"{stem}.jpg").convert("RGB"),
                    text=questions[stem]["question"],
                    padding="max_length",
                    max_length=40,
                    truncation=True,
                    return_tensors="pt",
                )
                calibration_model(**{name: value.cuda() for name, value in inputs.items()})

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
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--calib-questions", type=int, default=512)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_questions(args.out)
    else:
        calibrate(args.model_dir, args.data, args.calib_questions)


if __name__ == "__main__":
    main()
