# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: write ``fp8_activation_scales.json`` from NVIDIA's ModelOpt calibration.

NVIDIA publishes a ModelOpt NVFP4 export of this checkpoint
(``nvidia/diffusiongemma-26B-A4B-it-NVFP4``) that quantizes the routed experts
only. Its static per-tensor ``input_scale`` of an expert projection is the
ModelOpt max statistic ``max(abs(input)) / (6 * 448)``. The FP8 recipe uses the
same statistic, ``max(abs(input)) / 448``, so this tool reads the 3 x 128 input
scales of every layer and writes ``6 * input_scale`` (the largest over the
experts) for the packed gate/up and down projections. Only the safetensors
headers and the scalar scales are read; no weights are downloaded.

Users never run this tool. Run it once per supported checkpoint::

    python -m families.diffusion_gemma.calibrate_scales [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from .config import Config
from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    IDENTITY_VALUES,
    PROJECTIONS,
    final_norm_head,
    scale_key,
)

NVFP4_REPOSITORY = "nvidia/diffusiongemma-26B-A4B-it-NVFP4"
NVFP4_REVISION = "ec4ff3df205028f4e81c954c2227f9312b3ec2ea"
CHECKPOINT_REPOSITORY = "google/diffusiongemma-26B-A4B-it"
CHECKPOINT_REVISION = "f7f5b7f5fa82ffc52addd066915886d497f5517b"
NVFP4_ELEMENT_MAX = 6.0
# Scale-file stem -> NVFP4 export projections whose input it quantizes.
SOURCE_PROJECTIONS = {
    "experts_gate_up": ("gate_proj", "up_proj"),
    "experts_down": ("down_proj",),
}


def source_names(layer: int, experts: int, stem: str) -> list[str]:
    """NVFP4 export tensors whose input scales give the FP8 scale of ``layer.N.<stem>``."""
    return [
        f"model.decoder.layers.{layer}.experts.{expert}.{projection}.input_scale"
        for expert in range(experts)
        for projection in SOURCE_PROJECTIONS[stem]
    ]


def fp8_scale(nvfp4_input_scales) -> float:
    """FP8 input scale ``amax / 448`` from NVFP4 input scales ``amax / (6 * 448)``."""
    values = np.asarray(list(nvfp4_input_scales), dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("NVFP4 input scales must be finite and positive")
    return float(values.max() * NVFP4_ELEMENT_MAX)


class _RemoteSafetensors:
    """Read single tensors of a Hub safetensors checkpoint with ranged requests."""

    def __init__(self, repository: str, revision: str):
        from huggingface_hub import HfFileSystem, hf_hub_download

        self.fs = HfFileSystem()
        self.root = f"{repository}@{revision}"
        index = Path(hf_hub_download(repository, "model.safetensors.index.json", revision=revision))
        self.locations = json.loads(index.read_text())["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}

    def _header(self, filename: str) -> tuple[int, dict]:
        if filename not in self.headers:
            path = f"{self.root}/{filename}"
            size = struct.unpack("<Q", self.fs.cat_file(path, start=0, end=8))[0]
            self.headers[filename] = (
                8 + size,
                json.loads(self.fs.cat_file(path, start=8, end=8 + size)),
            )
        return self.headers[filename]

    def read(self, name: str) -> np.ndarray:
        filename = self.locations[name]
        offset, header = self._header(filename)
        entry = header[name]
        dtype = {"F32": np.float32, "BF16": np.uint16}[entry["dtype"]]
        start, end = entry["data_offsets"]
        data = self.fs.cat_file(f"{self.root}/{filename}", start=offset + start, end=offset + end)
        value = np.frombuffer(data, dtype=dtype).reshape(entry["shape"])
        if entry["dtype"] == "BF16":
            value = (value.astype(np.uint32) << 16).view(np.float32)
        return value


def calibrate(output: Path) -> dict:
    checkpoint = _RemoteSafetensors(CHECKPOINT_REPOSITORY, CHECKPOINT_REVISION)
    nvfp4 = _RemoteSafetensors(NVFP4_REPOSITORY, NVFP4_REVISION)
    from huggingface_hub import hf_hub_download

    config = Config.from_dir(
        Path(
            hf_hub_download(CHECKPOINT_REPOSITORY, "config.json", revision=CHECKPOINT_REVISION)
        ).parent
    )
    text = config.text_config
    norm = checkpoint.read("model.decoder.norm.weight")[:IDENTITY_VALUES]
    scales = {}
    for layer in range(text["num_hidden_layers"]):
        for stem in PROJECTIONS:
            names = source_names(layer, text["num_experts"], stem)
            scales[f"layer.{layer}.{stem}"] = fp8_scale(float(nvfp4.read(name)) for name in names)
        print(
            f"layer {layer}: "
            + ", ".join(f"{stem} {scales[f'layer.{layer}.{stem}']:.6g}" for stem in PROJECTIONS),
            flush=True,
        )
    table = json.loads(output.read_text()) if output.is_file() else {}
    table[scale_key(text)] = {
        "final_norm_head": final_norm_head(norm),
        "source": f"{NVFP4_REPOSITORY}@{NVFP4_REVISION} input_scale x {NVFP4_ELEMENT_MAX:g}",
        "scales": dict(
            sorted(scales.items(), key=lambda item: (int(item[0].split(".")[1]), item[0]))
        ),
    }
    output.write_text(json.dumps(table, indent=2) + "\n")
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    arguments = parser.parse_args(argv)
    calibrate(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
