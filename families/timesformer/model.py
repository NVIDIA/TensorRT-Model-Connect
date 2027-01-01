# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the fixed-geometry TimeSformer Kinetics-400 classifier."""

import json
from pathlib import Path


CONFIG = {
    "model_type": "timesformer",
    "attention_type": "divided_space_time",
    "hidden_act": "gelu",
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "num_channels": 3,
    "num_frames": 8,
    "image_size": 224,
    "patch_size": 16,
    "layer_norm_eps": 1e-6,
    "qkv_bias": True,
    "torch_dtype": "float32",
}
PROCESSOR = {
    "image_processor_type": "VideoMAEImageProcessor",
    "do_resize": True,
    "do_center_crop": True,
    "do_rescale": True,
    "do_normalize": True,
    "image_mean": [0.45] * 3,
    "image_std": [0.225] * 3,
    "resample": 2,
    "rescale_factor": 1 / 255,
    "size": {"shortest_edge": 224},
    "crop_size": {"height": 224, "width": 224},
}


def _matches(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _matches(actual[k], value) for k, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _matches(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def _require_fields(raw, expected):
    for key, value in expected.items():
        if not _matches(raw.get(key), value):
            raise ValueError(f"timesformer requires {key}={value!r}")


def validate_config(raw):
    _require_fields(
        raw,
        {
            "model_type": "timesformer",
            "architectures": ["TimesformerForVideoClassification"],
        },
    )
    # Omitted topology fields use the pinned Transformers defaults.
    _require_fields({**CONFIG, **raw}, CONFIG)
    labels = raw.get("id2label")
    if not isinstance(labels, dict) or labels.keys() != {str(i) for i in range(400)}:
        raise ValueError("timesformer requires id2label for class IDs 0 through 399")
    if any(not isinstance(label, str) or not label.strip() for label in labels.values()):
        raise ValueError("timesformer requires nonempty id2label names")
    if raw.get("num_labels", 400) != 400 or type(raw.get("num_labels", 400)) is not int:
        raise ValueError("timesformer requires num_labels=400")


def validate_processor(raw):
    # VideoMAE defaults match the geometry and transforms, but its default
    # normalization does not match the published TimeSformer processor.
    defaults = {
        key: value for key, value in PROCESSOR.items() if key not in ("image_mean", "image_std")
    }
    _require_fields({**defaults, **raw}, PROCESSOR)


def _read_json(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"timesformer duplicate key {key!r} in {path.name}")
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)
    if not isinstance(value, dict):
        raise ValueError(f"timesformer expected a JSON object in {path.name}")
    return value


def validate_tensor(name, value, shape):
    import torch

    if (
        type(value) is not torch.Tensor
        or value.layout != torch.strided
        or value.dtype != torch.float32
        or tuple(value.shape) != shape
        or not bool(torch.isfinite(value).all())
    ):
        raise ValueError(f"timesformer expected finite FP32 tensor {name} of shape {shape}")
    return value.detach().contiguous().numpy()


def weight_shapes(config, classes):
    width = config["hidden_size"]
    patch = config["patch_size"]
    tokens = (config["image_size"] // patch) ** 2
    emb = "timesformer.embeddings"
    shapes = {
        emb + ".cls_token": (1, 1, width),
        emb + ".position_embeddings": (1, tokens + 1, width),
        emb + ".time_embeddings": (1, config["num_frames"], width),
        emb + ".patch_embeddings.projection.weight": (width, 3, patch, patch),
        emb + ".patch_embeddings.projection.bias": (width,),
        "timesformer.layernorm.weight": (width,),
        "timesformer.layernorm.bias": (width,),
        "classifier.weight": (classes, width),
        "classifier.bias": (classes,),
    }
    for index in range(config["num_hidden_layers"]):
        layer = f"timesformer.encoder.layer.{index}."
        intermediate = config["intermediate_size"]
        for name in ("temporal_layernorm", "layernorm_before", "layernorm_after"):
            shapes[layer + name + ".weight"] = (width,)
            shapes[layer + name + ".bias"] = (width,)
        for name, inputs, outputs in (
            ("temporal_attention.attention.qkv", width, 3 * width),
            ("temporal_attention.output.dense", width, width),
            ("temporal_dense", width, width),
            ("attention.attention.qkv", width, 3 * width),
            ("attention.output.dense", width, width),
            ("intermediate.dense", width, intermediate),
            ("output.dense", intermediate, width),
        ):
            shapes[layer + name + ".weight"] = (outputs, inputs)
            shapes[layer + name + ".bias"] = (outputs,)
    return shapes


def load_weights(path):
    import torch
    from packaging.version import Version

    # The legacy archive requires a patched weights-only loader.
    if Version(torch.__version__) < Version("2.10.0"):
        raise RuntimeError("timesformer checkpoint loading requires torch>=2.10.0")
    state = torch.load(path, map_location="cpu", weights_only=True)
    shapes = weight_shapes(CONFIG, 400)
    if not isinstance(state, dict) or state.keys() != shapes.keys():
        raise ValueError("timesformer checkpoint tensor names differ from the Kinetics-400 schema")
    return {name: validate_tensor(name, state[name], shape) for name, shape in shapes.items()}


PRECISIONS = ("fp16", "fp32")


def build(request, writer):
    if (request.task, request.backend) != ("video_classification", "trt") or (
        request.precision not in PRECISIONS
    ):
        raise ValueError("timesformer requires video_classification, FP16 or FP32 and backend=trt")
    if request.dynamic_kv_cache is not False:
        raise NotImplementedError("timesformer does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("timesformer does not support max_prefill_tokens")
    for name, value, allowed in (
        ("max_batch_size", request.max_batch_size, (1,)),
        ("tensor_parallel_size", request.tensor_parallel_size, (1,)),
        ("context_parallel_size", request.context_parallel_size, (1,)),
        ("max_sequence_length", request.max_sequence_length, (None,)),
        ("mtp_seq_len", request.mtp_seq_len, (None,)),
        ("fp32_layers", request.fp32_layers, ((),)),
        ("quantization", request.quantization, (None, "none", "fp8")),
        ("video_num_frames", request.video_num_frames, (None, 8)),
        ("image_height", request.image_height, (None, 224)),
        ("image_width", request.image_width, (None, 224)),
    ):
        if not any(_matches(value, option) for option in allowed):
            raise ValueError(f"timesformer does not support the requested {name}")

    if request.quantization == "fp8" and request.precision != "fp16":
        raise ValueError("timesformer quantization fp8 requires precision fp16")

    root = Path(request.model_dir)
    validate_config(_read_json(root / "config.json"))
    validate_processor(_read_json(root / "preprocessor_config.json"))
    weights = load_weights(root / "pytorch_model.bin")

    from .graph import compile_engine

    quant = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        # The input scales are measured from this checkpoint now (see quantization.py).
        quant = make_quant_context(weights, CONFIG, PROCESSOR, request.quantization)
    plan = compile_engine(CONFIG, weights, request.verbose, request.precision, quant)
    writer.set_header(family="timesformer", task=request.task, backend=request.backend)
    writer.add_bytes("classifier.plan", plan)
    writer.add_json("runtime.json", {"schema_version": 1})
