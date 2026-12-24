# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a Conditional DETR checkpoint.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.conditional_detr.calibrate_fp8_scales --model-dir <original checkpoint>

The tool reads COCO 2017 validation images from the first parquet shard of the ungated
``detection-datasets/coco`` dataset, skipping every ``EVAL_STRIDE``-th row (those rows are
left for evaluation), preprocesses them with the checkpoint's image processor at their
native size (batch one, the shape the engine runs), runs them through a float32 TensorRT
engine of this family that also outputs the input of every quantizable projection, and
stores ``amax / 448``, where ``amax`` is the largest absolute input value seen by the
projection (the statistic of the ModelOpt ``FP8_DEFAULT_CFG`` max calibration). The float32
engine matches the Transformers model to about 1e-4. A projection whose scale is more than
``OUTLIER_RATIO`` times the median of its kind, or whose input is all zeros, is stored as
``null`` and stays unquantized. Needs a GPU, ``transformers`` (image processor) and network
access (or the dataset in the Hugging Face cache).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    projection_names,
    scale_key,
)

DATASET = "detection-datasets/coco"
DATASET_REVISION = "cf0b22332314a937e9dc8a1957b21725430bb41d"
DATASET_FILE = "data/val-00000-of-00002-c4f2e391ee4aba11.parquet"
EVAL_STRIDE = 12
_LAYER_INDEX = re.compile(r"layers\.\d+\.")


def is_calibration_row(row: int) -> bool:
    """Rows used for calibration; every ``EVAL_STRIDE``-th row is kept for evaluation."""
    return row % EVAL_STRIDE != 0


def load_images(count: int):
    """The first ``count`` calibration images as RGB PIL images."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    path = hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    pictures, row = [], 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["image"]):
        for record in batch.to_pylist():
            if is_calibration_row(row):
                pictures.append(Image.open(io.BytesIO(record["image"]["bytes"])).convert("RGB"))
                if len(pictures) == count:
                    return pictures
            row += 1
    return pictures


def kind_of(name: str) -> str:
    """The projection kind shared by all layers: ``...layers.3.fc1`` -> ``...layers.fc1``."""
    return _LAYER_INDEX.sub("layers.", name)


def mark_outliers(amax: dict[str, float]) -> dict[str, float | None]:
    """Scales ``amax / 448``; ``None`` for an all-zero input or an outlier of its kind."""
    by_kind: dict[str, list[float]] = {}
    for name, value in amax.items():
        if value > 0:
            by_kind.setdefault(kind_of(name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    for name, value in amax.items():
        outlier = value > OUTLIER_RATIO * median.get(kind_of(name), value)
        table[name] = None if value <= 0 or outlier else value / FP8_E4M3_MAX
    return table


def _recording_graph(network, weights, names):
    """A float32 graph that also records the input tensor of every projection in ``names``."""
    from .graph import Graph

    recorded = {}

    class _Recorder(Graph):
        def linear(self, tensor, name, width):
            if name in names and name not in recorded:
                recorded[name] = tensor
            return super().linear(tensor, name, width)

    return _Recorder(network, weights), recorded


def calibrate(model_dir: Path, images) -> tuple[str, dict[str, float | None]]:
    """Return the scale-file key and the scales of ``model_dir`` over ``images``."""
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers import ConditionalDetrImageProcessor

    from .checkpoint import read_config
    from .weights import load_weights

    config = read_config(model_dir)
    weights = load_weights(model_dir, config)
    names = projection_names(config)
    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, -1, -1))
    graph, recorded = _recording_graph(network, weights, set(names))
    logits, boxes = graph.outputs(pixels, config)
    logits.name, boxes.name = "logits", "pred_boxes"
    network.mark_output(logits)
    network.mark_output(boxes)
    for name, tensor in recorded.items():
        tensor.name = f"input:{name}"
        network.mark_output(tensor)
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    longest = config.preprocessing["longest_edge"]
    profile = builder.create_optimization_profile()
    profile.set_shape("pixel_values", (1, 3, 1, 1), (1, 3, 800, 800), (1, 3, longest, longest))
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("could not build the float32 calibration engine")
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    processor = ConditionalDetrImageProcessor.from_pretrained(model_dir)
    outputs = [
        engine.get_tensor_name(index)
        for index in range(engine.num_io_tensors)
        if engine.get_tensor_mode(engine.get_tensor_name(index)) == trt.TensorIOMode.OUTPUT
    ]
    amax = dict.fromkeys(names, 0.0)
    stream = torch.cuda.Stream()
    for image in images:
        values = processor(images=image, return_tensors="pt")["pixel_values"].cuda().contiguous()
        context.set_input_shape("pixel_values", tuple(values.shape))
        context.set_tensor_address("pixel_values", values.data_ptr())
        buffers = {}
        for name in outputs:
            shape = tuple(context.get_tensor_shape(name))
            buffers[name] = torch.empty(shape, dtype=torch.float32, device="cuda")
            context.set_tensor_address(name, buffers[name].data_ptr())
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("calibration engine failed")
        stream.synchronize()
        for name, tensor in recorded.items():
            value = float(buffers[tensor.name].abs().max())
            amax[name] = max(amax[name], value)
    if not np.isfinite(list(amax.values())).all():
        raise RuntimeError("calibration saw a non-finite projection input")
    return scale_key(config, weights), mark_outliers(amax)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=512, help="calibration images")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    key, table = calibrate(args.model_dir, load_images(args.count))
    current = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    current[key] = table
    args.out.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    skipped = sorted(name for name, value in table.items() if value is None)
    print(f"{key}: {len(table)} projections, unquantized: {skipped}")


if __name__ == "__main__":
    main()
