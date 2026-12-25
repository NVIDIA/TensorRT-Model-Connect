# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kosmos-2.5 full patch/row/column vision encoder with a fixed 4096-patch grid."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

# Graph precision -> NumPy and TensorRT type of the work tensors.
WORK_TYPES = {"fp16": (np.float16, trt.float16), "fp32": (np.float32, trt.float32)}


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if model.get("model_type") != "kosmos-2.5" or model.get("architectures") != [
        "Kosmos2_5ForConditionalGeneration"
    ]:
        raise ValueError("kosmos2_5 requires Kosmos2_5ForConditionalGeneration metadata")
    cfg = model["vision_config"]
    if (
        cfg.get("model_type") != "kosmos_2_5_vision_model"
        or cfg.get("dense_act_fn") != "gelu_new"
        or cfg.get("is_decoder", False)
        or cfg.get("add_cross_attention", False)
        or cfg.get("max_num_patches") != 4096
        or cfg.get("patch_embed_hidden_size") != 768
    ):
        raise NotImplementedError(
            "kosmos2_5 supports the bidirectional gated tanh-GELU vision encoder with 16-pixel RGB patches"
        )
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "head_dim",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"kosmos2_5 requires a positive integer {key}")
    if cfg["num_attention_heads"] * cfg["head_dim"] != cfg["hidden_size"]:
        raise ValueError("kosmos2_5 head geometry disagrees with hidden size")
    if not math.isfinite(cfg.get("layer_norm_eps", 0)) or cfg.get("layer_norm_eps", 0) <= 0:
        raise ValueError("kosmos2_5 requires a positive finite normalization epsilon")
    if (
        processor.get("image_processor_type") != "Kosmos2_5ImageProcessor"
        or not processor.get("do_normalize", True)
        or not processor.get("do_convert_rgb", True)
        or processor.get("max_patches", 4096) != 4096
        or processor.get("patch_size", dict(height=16, width=16)) != dict(height=16, width=16)
    ):
        raise NotImplementedError(
            "kosmos2_5 requires per-image standardization and the published 4096-patch processor"
        )
    return dict(cfg), dict(
        input_image_h=1024,
        input_image_w=1024,
        outputs=[dict(name="document_features", channels=cfg["hidden_size"], stride=16)],
    )


def build_engine(weights, cfg, *, verbose=False, precision="fp32"):
    """Serialize the encoder; in fp16 the RMS statistics stay FP32, the input and output
    are FP32 in every precision."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    # The shallower tactic search preserves FP32 feature parity on the
    # original and mirrored checkpoint fixtures on ARM and x86 references.
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    width, heads, dim = (cfg[k] for k in ("hidden_size", "num_attention_heads", "head_dim"))
    grid, patch, length = 64, 16, 4096
    dtype, work = WORK_TYPES[precision]
    arrays = []

    def constant(values, kind=None):
        array = np.ascontiguousarray(values, dtype=kind or dtype)
        arrays.append(array)
        return network.add_constant(array.shape, array).get_output(0)

    def cast(source, kind):
        if source.dtype == kind:
            return source
        return network.add_cast(source, kind).get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def add(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(source, prefix):
        weight = weights[prefix + ".weight"]
        table = constant(weight[None])
        output = network.add_matrix_multiply(
            source, trt.MatrixOperation.NONE, table, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        bias = weights.get(prefix + ".bias")
        if bias is not None:
            output = add(output, constant(bias.reshape(1, 1, -1)))
        return output

    def norm(source, prefix):
        # RMS statistics in FP32: the squared residual stream overflows fp16.
        source = cast(source, trt.float32)
        variance = network.add_reduce(
            multiply(source, source), trt.ReduceOperation.AVG, 1 << 2, True
        ).get_output(0)
        shifted = add(variance, constant(np.full((1, 1, 1), cfg["layer_norm_eps"]), np.float32))
        denominator = network.add_unary(shifted, trt.UnaryOperation.SQRT).get_output(0)
        inverse = network.add_elementwise(
            constant(np.ones((1, 1, 1)), np.float32), denominator, trt.ElementWiseOperation.DIV
        ).get_output(0)
        normalized = cast(multiply(source, inverse), work)
        return multiply(normalized, constant(weights[prefix + ".weight"].reshape(1, 1, width)))

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, 1024, 1024))
    # Reference patches are row/column-major, with RGB innermost within each patch.
    patches = shuffle(pixels, (1, 3, grid, patch, grid, patch), (0, 2, 4, 3, 5, 1))
    patches = cast(shuffle(patches, (1, length, 768)), work)
    hidden = linear(patches, "embeddings.patch_projection")
    rows = np.repeat(np.arange(1, grid + 1), grid)
    columns = np.tile(np.arange(1, grid + 1), grid)
    for prefix, ids in (("row_embedder", rows), ("column_embedder", columns)):
        table = weights["embeddings." + prefix + ".weight"]
        if table.shape != (cfg["max_num_patches"], width):
            raise ValueError(
                "kosmos2_5 learned position embedding dimensions disagree with metadata"
            )
        hidden = add(hidden, constant(table[ids][None]))
    layers = {int(k.split(".")[2]) for k in weights if k.startswith("encoder.layer.")}
    if layers != set(range(cfg["num_hidden_layers"])):
        raise ValueError("kosmos2_5 vision depth disagrees with checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"encoder.layer.{index}"
        source = norm(hidden, prefix + ".pre_attention_layer_norm")
        q, k, v = [
            shuffle(
                linear(source, prefix + f".attention.{name}"), (1, length, heads, dim), (0, 2, 1, 3)
            )
            for name in ("query", "key", "value")
        ]
        # Center keys across patches to remove the common score offset before
        # the dot product. Softmax is invariant to this offset for each query.
        key_mean = network.add_reduce(k, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
        k = network.add_elementwise(k, key_mean, trt.ElementWiseOperation.SUB).get_output(0)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = multiply(scores, constant(np.full((1, 1, 1, 1), dim**-0.5)))
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuffle(context, (1, heads, length, dim), (0, 2, 1, 3))
        hidden = add(
            hidden, linear(shuffle(context, (1, length, width)), prefix + ".attention.output")
        )
        source = norm(hidden, prefix + ".pre_mlp_layer_norm")
        gate = network.add_activation(
            linear(source, prefix + ".mlp.wi_0"), trt.ActivationType.GELU_TANH
        ).get_output(0)
        hidden = add(
            hidden, linear(multiply(gate, linear(source, prefix + ".mlp.wi_1")), prefix + ".mlp.wo")
        )
    hidden = norm(hidden, "layernorm")
    output = cast(shuffle(hidden, (1, grid, grid, width), (0, 3, 1, 2)), trt.float32)
    output.name = "document_features"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("kosmos2_5 engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("kosmos2_5 supports image_to_spatial_features on TensorRT")
    if request.precision not in WORK_TYPES or request.quantization not in (None, "none"):
        raise NotImplementedError("kosmos2_5 supports unquantized fp16 and fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("kosmos2_5 does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("kosmos2_5 supports one image on one GPU")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError("kosmos2_5 features have no language or video build options")
    if any(v is not None and v != 1024 for v in (request.image_height, request.image_width)):
        raise NotImplementedError("kosmos2_5 supports the 1024-pixel document grid")
    cfg, runtime = resolve(request.model_dir)
    from safetensors import safe_open

    index = json.loads((Path(request.model_dir) / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    selected = {name: shard for name, shard in index.items() if name.startswith("vision_model.")}
    weights = {}
    for shard in sorted(set(selected.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("kosmos2_5 weight index has an invalid shard filename")
        with safe_open(
            str(Path(request.model_dir) / shard), framework="pt", device="cpu"
        ) as stream:
            for name, owner in selected.items():
                if owner == shard:
                    weights[name.removeprefix("vision_model.")] = (
                        stream.get_tensor(name).float().numpy()
                    )
    if not weights:
        raise ValueError("kosmos2_5 checkpoint has no vision encoder weights")
    writer.set_header(family="kosmos2_5", task=request.task, backend=request.backend)
    plan = build_engine(weights, cfg, verbose=request.verbose, precision=request.precision)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", runtime)
