# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete HyperCLOVAX Qwen2.5-style vision encoder, merger and linear projector.

fp16 (the default) runs the attention and feed-forward projections, the rotary positions, the
attention, the merger and the projector in float16. The patch projection, the residual stream
and the RMS normalization statistics stay float32, and the engine input and output are float32
at every precision, so the runtime is the same. fp32 keeps the float32 engine with TF32 off.
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt
from . import graph as g

PRECISIONS = ("fp16", "fp32")
# Power-of-two output scale of the float16 feed-forward down projection (see down_projection).
DOWN_SCALE = 16.0


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "processor_config.json").read_text())["image_processor"]
    if model.get("model_type") != "hyperclovax_vision_v2" or model.get("architectures") != [
        "HyperCLOVAXVisionV2ForConditionalGeneration"
    ]:
        raise ValueError("hyperclovax_vision requires HyperCLOVAXVisionV2 metadata")
    cfg = model["vision_config"]
    if (
        cfg.get("model_type") != "qwen2_5_vl_vision"
        or cfg.get("hidden_act") != "silu"
        or cfg.get("in_channels") != 3
        or cfg.get("temporal_patch_size") != 2
        or cfg.get("patch_size") != 14
        or cfg.get("spatial_merge_size") != 2
        or cfg.get("window_size") != 112
        or model.get("vision_projector_type") != "linear"
        or model.get("proj_prenorm", False)
        or model.get("anyres", False)
    ):
        raise NotImplementedError(
            "hyperclovax_vision supports the RGB two-frame patch encoder with 2x2 merging and linear projection"
        )
    for key in ("hidden_size", "depth", "intermediate_size", "num_heads", "out_hidden_size"):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"hyperclovax_vision requires a positive integer {key}")
    if cfg["hidden_size"] % cfg["num_heads"] or (cfg["hidden_size"] // cfg["num_heads"]) % 4:
        raise ValueError(
            "hyperclovax_vision requires complete heads divisible by four for 2D rotary"
        )
    full = cfg.get("fullatt_block_indexes")
    if (
        not isinstance(full, list)
        or not full
        or full != sorted(set(full))
        or any(type(i) is not int or not 0 <= i < cfg["depth"] for i in full)
    ):
        raise ValueError("hyperclovax_vision full-attention stages disagree with encoder depth")
    if type(model.get("hidden_size")) is not int or model["hidden_size"] < 1:
        raise ValueError("hyperclovax_vision projector output width is invalid")
    if (
        processor.get("image_processor_type") != "Qwen2VLImageProcessor"
        or processor.get("resize_mode") != "smart_resize"
        or processor.get("do_center_crop", False)
        or not all(
            processor.get(k) for k in ("do_convert_rgb", "do_normalize", "do_rescale", "do_resize")
        )
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
        or processor.get("patch_size") != 14
        or processor.get("merge_size") != 2
        or processor.get("temporal_patch_size") != 2
        or processor.get("image_mean") != [0.48145466, 0.4578275, 0.40821073]
        or processor.get("image_std") != [0.26862954, 0.26130258, 0.27577711]
        or not processor.get("min_pixels", 3136) <= 224**2 <= processor.get("max_pixels", 2073600)
    ):
        raise NotImplementedError(
            "hyperclovax_vision requires the published CLIP-normalized native 224-pixel processor subset"
        )
    return dict(cfg, projector_width=model["hidden_size"]), dict(
        input_image_h=224,
        input_image_w=224,
        image_mean=processor["image_mean"],
        image_std=processor["image_std"],
        outputs=[dict(name="image_features", channels=model["hidden_size"], stride=28)],
    )


def patch_order(grid=16, merge=2, window=4):
    """Return physical patch order and the inverse merged window permutation."""
    canonical = (
        np.arange(grid * grid)
        .reshape(grid // merge, merge, grid // merge, merge)
        .transpose(0, 2, 1, 3)
        .reshape(-1, merge * merge)
    )
    side = grid // merge
    windows = (
        np.arange(side * side)
        .reshape(side // window, window, side // window, window)
        .transpose(0, 2, 1, 3)
        .reshape(-1)
    )
    return canonical[windows].reshape(-1).astype(np.int32), np.argsort(windows).astype(np.int32)


def build_engine(weights, cfg, *, verbose=False, precision="fp32"):
    """Serialize the engine in ``precision`` (fp16 or fp32)."""
    if precision not in PRECISIONS:
        raise ValueError(f"hyperclovax_vision builds {' or '.join(PRECISIONS)}, got {precision!r}")
    # TensorRT keeps only a pointer to constant data until the engine is built, and a float16
    # copy of a float32 checkpoint tensor has no other owner: hold every buffer here.
    buffers = []
    plan = _build_engine(weights, cfg, buffers, verbose=verbose, precision=precision)
    buffers.clear()
    return plan


def _build_engine(weights, cfg, buffers, *, verbose, precision):
    work, work_np = (trt.float16, np.float16) if precision == "fp16" else (trt.float32, np.float32)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    width, heads, length, grid, patch = cfg["hidden_size"], cfg["num_heads"], 256, 16, 14
    dim = width // heads

    def constant(value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        buffers.append(value)
        return network.add_constant(value.shape, value).get_output(0)

    def cast(source, dtype):
        return source if source.dtype == dtype else network.add_cast(source, dtype).get_output(0)

    def add(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def matmul(source, kernel, bias=None):
        """``source @ kernel.T + bias`` in the work precision."""
        rank = len(source.shape)
        table = constant(kernel.reshape((1,) * (rank - 2) + kernel.shape), work_np)
        output = network.add_matrix_multiply(
            source, trt.MatrixOperation.NONE, table, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is None:
            return output
        return add(output, constant(bias.reshape((1,) * (rank - 1) + (-1,)), work_np))

    def linear(source, prefix):
        return matmul(source, weights[prefix + ".weight"], weights.get(prefix + ".bias"))

    def norm(source, prefix):
        """RMS normalization of a float32 tensor, computed in float32."""
        squared = multiply(source, source)
        variance = network.add_reduce(squared, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
        denominator = network.add_unary(
            add(variance, constant(np.full((1, 1, 1), 1e-6))), trt.UnaryOperation.SQRT
        ).get_output(0)
        inverse = network.add_elementwise(
            constant(np.ones((1, 1, 1))), denominator, trt.ElementWiseOperation.DIV
        ).get_output(0)
        return multiply(
            multiply(source, inverse), constant(weights[prefix + ".weight"].reshape(1, 1, -1))
        )

    def down_projection(source, prefix):
        """Float32 output of the feed-forward down projection.

        The down projection of a few blocks writes values close to the float16 limit (about
        49,000 in the last block of the released checkpoint on real images). In float16 its
        product is taken with the weight scaled by ``1 / 16`` and is rescaled in float32.
        """
        if work == trt.float32:
            return linear(source, prefix)
        kernel = weights[prefix + ".weight"] / np.float32(DOWN_SCALE)
        output = cast(matmul(source, kernel), trt.float32)
        output = multiply(output, constant(np.full((1, 1, 1), DOWN_SCALE)))
        return add(output, constant(weights[prefix + ".bias"].reshape(1, 1, -1)))

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, 224, 224))
    patches = shuffle(pixels, (1, 3, grid, patch, grid, patch), (0, 2, 4, 1, 3, 5))
    patches = shuffle(patches, (1, length, 3 * patch * patch))
    # Repeat the single image along the temporal axis inside each RGB patch.
    repeated = (
        np.arange(3 * patch * patch).reshape(3, 1, patch, patch).repeat(2, axis=1).reshape(-1)
    )
    patches = network.add_gather(patches, constant(repeated, np.int32), 2).get_output(0)
    kernel = weights["vision.patch_embed.proj.weight"]
    if kernel.shape != (width, 3, 2, patch, patch):
        raise ValueError("hyperclovax_vision patch projection disagrees with metadata")
    # The patch projection and the residual stream stay float32.
    hidden = g.add_linear(network, patches, kernel.reshape(width, -1))
    order, reverse = patch_order()
    hidden = network.add_gather(hidden, constant(order, np.int32), 1).get_output(0)
    inverse = np.float32(1) / np.power(
        np.float32(10000), np.arange(0, dim // 2, 2, dtype=np.float32) / np.float32(dim // 2)
    )
    angles = np.concatenate(
        [(order // grid)[:, None] * inverse, (order % grid)[:, None] * inverse], axis=1
    ).astype(np.float32)
    angles = np.concatenate([angles, angles], axis=1)
    rotation = np.concatenate([np.arange(dim // 2, dim), np.arange(dim // 2)]).astype(np.int32)
    signs = constant(
        np.concatenate([-np.ones(dim // 2), np.ones(dim // 2)]).reshape(1, 1, 1, dim), work_np
    )

    def rotate(source, batches, tokens):
        half = multiply(
            network.add_gather(source, constant(rotation, np.int32), 3).get_output(0), signs
        )
        cosine = constant(np.cos(angles).reshape(batches, 1, tokens, dim), work_np)
        sine = constant(np.sin(angles).reshape(batches, 1, tokens, dim), work_np)
        return add(multiply(source, cosine), multiply(half, sine))

    found = {int(k.split(".")[2]) for k in weights if k.startswith("vision.blocks.")}
    if found != set(range(cfg["depth"])):
        raise ValueError("hyperclovax_vision checkpoint encoder depth disagrees with metadata")
    for index in range(cfg["depth"]):
        prefix = f"vision.blocks.{index}"
        source = cast(norm(hidden, prefix + ".norm1"), work)
        kernel, bias = weights[prefix + ".attn.qkv.weight"], weights[prefix + ".attn.qkv.bias"]
        batches, tokens = (1, length) if index in cfg["fullatt_block_indexes"] else (4, 64)
        q, k, v = [
            shuffle(
                matmul(
                    source, kernel[i * width : (i + 1) * width], bias[i * width : (i + 1) * width]
                ),
                (batches, tokens, heads, dim),
                (0, 2, 1, 3),
            )
            for i in range(3)
        ]
        # Scale the query before the score product so the scores stay in the float16 range.
        q = multiply(
            rotate(q, batches, tokens), constant(np.full((1, 1, 1, 1), dim**-0.5), work_np)
        )
        k = rotate(k, batches, tokens)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuffle(context, (batches, heads, tokens, dim), (0, 2, 1, 3))
        attended = linear(shuffle(context, (1, length, width)), prefix + ".attn.proj")
        hidden = add(hidden, cast(attended, trt.float32))
        source = cast(norm(hidden, prefix + ".norm2"), work)
        gate = linear(source, prefix + ".mlp.gate_proj")
        gate = multiply(
            gate, network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        )
        inner = multiply(gate, linear(source, prefix + ".mlp.up_proj"))
        hidden = add(hidden, down_projection(inner, prefix + ".mlp.down_proj"))
    hidden = cast(norm(hidden, "vision.merger.ln_q"), work)
    hidden = shuffle(hidden, (1, length // 4, 4 * width))
    hidden = linear(
        g.add_gelu(network, linear(hidden, "vision.merger.mlp.0"), work_np), "vision.merger.mlp.2"
    )
    hidden = network.add_gather(hidden, constant(reverse, np.int32), 1).get_output(0)
    hidden = cast(linear(hidden, "projector"), trt.float32)
    output = shuffle(hidden, (1, 8, 8, cfg["projector_width"]), (0, 3, 1, 2))
    output.name = "image_features"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("hyperclovax_vision engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("hyperclovax_vision supports image_to_spatial_features on TensorRT")
    if request.precision not in PRECISIONS or request.quantization not in (None, "none"):
        raise NotImplementedError("hyperclovax_vision supports unquantized fp16 and fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("hyperclovax_vision does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("hyperclovax_vision supports one image on one GPU")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError(
            "hyperclovax_vision features have no language or video build options"
        )
    if any(v is not None and v != 224 for v in (request.image_height, request.image_width)):
        raise NotImplementedError("hyperclovax_vision supports native 224-pixel images")
    cfg, runtime = resolve(request.model_dir)
    from safetensors import safe_open

    index = json.loads((Path(request.model_dir) / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    selected = {
        k: v
        for k, v in index.items()
        if k.startswith(("model.vision_model.", "model.vision_projector."))
    }
    weights = {}
    for shard in sorted(set(selected.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("hyperclovax_vision weight index has an invalid shard filename")
        with safe_open(
            str(Path(request.model_dir) / shard), framework="pt", device="cpu"
        ) as stream:
            for name, owner in selected.items():
                if owner == shard:
                    key = name.replace("model.vision_model.", "vision.").replace(
                        "model.vision_projector.", "projector."
                    )
                    weights[key] = stream.get_tensor(name).float().numpy()
    if not weights:
        raise ValueError("hyperclovax_vision checkpoint has no vision weights")
    writer.set_header(family="hyperclovax_vision", task=request.task, backend=request.backend)
    plan = build_engine(weights, cfg, verbose=request.verbose, precision=request.precision)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", runtime)
