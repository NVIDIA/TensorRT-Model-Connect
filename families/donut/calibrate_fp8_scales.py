# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the Donut IRS form classifier.

Not used when building an engine. Calibrate the supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.donut.calibrate_fp8_scales calibrate \\
        --model-dir <original checkpoint> --images <directory of page images>

The committed scales were calibrated on IRS form pages: 102 PDF files of 27 public IRS
forms (the classifier's form types plus 1040-ES, 1040-X, Schedule H, 1099-MISC, 2441,
4562, 8829 and 8863; the current revision and the 2021 to 2023 revisions where
irs.gov has them), with pages 1 to 4 rendered at 100 dpi to PNG by
``pdftoppm -r 100 -png -l 4``: 203 pages. The pages are sorted by file name; the even
positions calibrate (``split_indices``) and the odd positions are left for evaluation.

``calibrate`` loads the encoder and the classification head in PyTorch (Transformers
``DonutSwinModel`` plus the checkpoint's linear head), resizes each page to 1920 x 2560
with Lanczos as the model card does, applies the checkpoint's image processor, runs
ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) and stores ``input_quantizer.amax / 448``
of every quantized module under the checkpoint key (see ``quantization.scale_key``).
It needs a GPU.

A module whose input scale is more than 20 times the median of the same kind has a
massive activation and is not quantized: its entry is stored as ``null``, so the build
leaves it in fp16 on purpose, while a module that is missing from the file is an error.
The quantized modules are listed by ``quantization.calibrated_names``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, calibrated_names, scale_key

_KIND = re.compile(r"^swin\.encoder\.layers\.\d+\.(?:blocks\.\d+\.)?")
_OUTLIER_RATIO = 20.0
_SUFFIXES = (".png", ".jpg", ".jpeg")


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of a Transformers module path, or None when it is not quantized."""
    return module_name if module_name in set(calibrated_names()) else None


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace the scale of a module far above the median of its kind by ``None``.

    The kind is the module name without the stage and block index (for example
    ``intermediate.dense``). Returns the table (``None`` marks an unquantized module) and
    the sorted names of the modules left unquantized.
    """
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(_KIND.sub("", name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median[_KIND.sub("", name)]:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def page_paths(images: Path) -> list[Path]:
    """Page images of ``images``, sorted by file name."""
    return sorted(path for path in images.iterdir() if path.suffix.lower() in _SUFFIXES)


def split_indices(total: int) -> tuple[list[int], list[int]]:
    """Calibration (even positions) and held-out (odd positions) page indices."""
    return list(range(0, total, 2)), list(range(1, total, 2))


def calibrate(model_dir: Path, images: Path) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the checkpoint key."""
    import modelopt.torch.quantization as mtq
    import torch
    from PIL import Image
    from safetensors.numpy import load_file
    from safetensors.torch import load_file as load_torch_file
    from transformers import DonutImageProcessor, DonutSwinConfig, DonutSwinModel

    from . import config

    model_dir = Path(model_dir)
    # The weights the build reads, so the key (weight sums) matches at build time.
    key = scale_key(load_file(model_dir / "model.safetensors"))
    paths = page_paths(images)
    calibration, _ = split_indices(len(paths))
    if not calibration:
        raise RuntimeError(f"no page images in {images}")

    swin_config = DonutSwinConfig.from_pretrained(model_dir, local_files_only=True)

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.swin = DonutSwinModel(swin_config)
            self.classifier = torch.nn.Linear(self.swin.num_features, swin_config.num_labels)

        def forward(self, pixel_values):
            return self.classifier(self.swin(pixel_values=pixel_values).pooler_output)

    model = Classifier()
    model.load_state_dict(load_torch_file(model_dir / "model.safetensors"), strict=True)
    model = model.eval().cuda()
    processor = DonutImageProcessor.from_pretrained(model_dir, local_files_only=True)

    def pixels(path):
        with Image.open(path) as source:
            page = source.convert("RGB").resize(
                (config.WIDTH, config.HEIGHT), Image.Resampling.LANCZOS
            )
        return processor(images=page, return_tensors="pt")["pixel_values"]

    def forward_loop(calibration_model) -> None:
        """Feed every calibration page through the model once."""
        with torch.no_grad():
            for index in calibration:
                calibration_model(pixels(paths[index]).cuda())

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        if projection_name(name) is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[name] = float(amax) / FP8_E4M3_MAX
    # Every module must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    expected = set(calibrated_names())
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} modules")
    table, excluded = split_outlier_scales(scales)
    if excluded:
        print(f"massive activations, left in fp16 (null): {excluded}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = dict(sorted(table.items()))
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {len(table)} scales ({len(excluded)} null) from {len(calibration)} pages for {key!r}"
    )


def main() -> None:
    """Parse the command line and run the calibration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    calibrate(args.model_dir, args.images)


if __name__ == "__main__":
    main()
