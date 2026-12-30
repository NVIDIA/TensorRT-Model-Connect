# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Granite Vision SigLIP, window Q-Formers and deepstack Granite decoder."""

import json
from pathlib import Path

import ml_dtypes  # noqa: F401 -- checkpoint BF16 NumPy registration
import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt

from .graph import Graph


def projector(g, x, config, prefix, offset=None, debug=False):
    c, q = config["vision_config"], config["qformer_config"]
    side, h = c["image_size"] // c["patch_size"], c["hidden_size"]
    query_side, window_side = map(int, config["downsample_rate"].split("/"))
    windows = side // window_side
    batch = x.shape[0]
    x = g.norm(x, prefix + ".norm", 1e-6)

    def window(value, source_side, size):
        value = g.reshape(value, (batch, windows, size, windows, size, h))
        value = g.transpose(value, (0, 1, 3, 2, 4, 5))
        return g.reshape(value, (batch * windows * windows, size * size, h))

    context = window(x, side, window_side)
    grid = g.reshape(x, (batch, side, side, h))
    if offset is None:
        spatial = g.transpose(grid, (0, 3, 1, 2))
        pool = g.n.add_pooling_nd(spatial, trt.PoolingType.AVERAGE, (2, 2))
        pool.stride_nd = (2, 2)
        reduced = g.transpose(pool.get_output(0), (0, 2, 3, 1))
    else:
        reduced = g.n.add_slice(
            grid, (0, offset // 2, offset % 2, 0), (batch, side // 2, side // 2, h), (1, 2, 2, 1)
        ).get_output(0)
    query = window(reduced, side // 2, query_side)
    query = g.add(query, g.constant(g.weight(prefix + ".query")))
    context = g.add(context, g.constant(g.weight(prefix + ".image_positions")))
    p = prefix + ".qformer"
    x = g.norm(query, p + ".layernorm", q["layer_norm_eps"])
    for i in range(q["num_hidden_layers"]):
        b = f"{p}.encoder.layer.{i}"
        for name, source in (("attention", x), ("crossattention", context)):
            if name == "crossattention" and i % q["cross_attention_frequency"]:
                continue
            a = b + "." + name
            z = g.attention(
                g.linear(x, a + ".attention.query"),
                g.linear(source, a + ".attention.key"),
                g.linear(source, a + ".attention.value"),
                q["num_attention_heads"],
                q["num_attention_heads"],
                h // q["num_attention_heads"],
            )
            x = g.norm(
                g.add(x, g.linear(z, a + ".output.dense")),
                a + ".output.LayerNorm",
                q["layer_norm_eps"],
            )
        z = g.gelu(g.linear(x, b + ".intermediate_query.dense"))
        x = g.norm(
            g.add(x, g.linear(z, b + ".output_query.dense")),
            b + ".output_query.LayerNorm",
            q["layer_norm_eps"],
        )
    x = g.reshape(x, (batch, windows, windows, query_side, query_side, h))
    x = g.transpose(x, (0, 1, 3, 2, 4, 5))
    x = g.reshape(x, (batch, (windows * query_side) ** 2, h))
    return g.linear(x, prefix + ".out_linear")


def vision(g, config, debug=False):
    c, p = config["vision_config"], "model.vision_tower"
    h, heads, patch, size = (
        c["hidden_size"],
        c["num_attention_heads"],
        c["patch_size"],
        c["image_size"],
    )
    side = size // patch
    pixels = g.n.add_input("pixel_values", trt.float32, (2, 3, size, size))
    x = g.conv(pixels, p + ".embeddings.patch_embedding", stride=patch)
    x = g.reshape(x, (2, h, side * side), (0, 2, 1))
    x = g.add(x, g.constant(g.weight(p + ".embeddings.position_embedding.weight")[None]))
    hidden = [x]
    if debug:
        g.output(x, "vision_embedding")
    for i in range(c["num_hidden_layers"]):
        b = f"{p}.encoder.layers.{i}"
        y = g.norm(x, b + ".layer_norm1", c["layer_norm_eps"])
        q, k, v = [g.linear(y, b + ".self_attn." + name) for name in ("q_proj", "k_proj", "v_proj")]
        x = g.add(
            x, g.linear(g.attention(q, k, v, heads, heads, h // heads), b + ".self_attn.out_proj")
        )
        y = g.norm(x, b + ".layer_norm2", c["layer_norm_eps"])
        x = g.add(x, g.linear(g.gelu_tanh(g.linear(y, b + ".mlp.fc1")), b + ".mlp.fc2"))
        hidden.append(x)
        if debug:
            g.output(x, f"vision_layer_{i}")
    feature_side = side // 2
    selections = [
        (v, layer, f"model.layerwise_projectors.{i}", None)
        for i, (v, layer) in enumerate(config["deepstack_layer_map"])
    ]
    selections += [
        (config["spatial_vision_layer"], layer, f"model.spatial_projectors.{i}", i)
        for i, layer in enumerate(config["spatial_target_layers"])
    ]
    for v, layer, prefix, offset in selections:
        features = projector(g, hidden[v], config, prefix, offset, debug)
        th = config["text_config"]["hidden_size"]
        base = g.slice(features, (0, 0, 0), (1, feature_side * feature_side, th))
        tile = g.slice(features, (1, 0, 0), (1, feature_side * feature_side, th))
        tile = g.reshape(tile, (feature_side, feature_side, th))
        newline = np.broadcast_to(g.weight("model.image_newline"), (feature_side, 1, th))
        tile = g.cat([tile, g.constant(newline)], 1)
        packed = g.cat([base, g.reshape(tile, (1, feature_side * (feature_side + 1), th))], 1)
        g.output(packed, f"features_{layer}")


def text(g, config, capacity, debug=False):
    c, p = config["text_config"], "model.language_model"
    h, heads, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    dim = h // heads
    side = config["vision_config"]["image_size"] // config["vision_config"]["patch_size"] // 2
    count = side * side * 2 + side
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    positions = g.n.add_input("image_indices", trt.int32, (1, capacity))
    last = g.n.add_input("last_index", trt.int32, (1,))
    embedding = g.constant(g.weight(p + ".embed_tokens.weight"))
    x = g.n.add_gather(embedding, ids, 0).get_output(0)
    x = g.mul(x, c["embedding_multiplier"])
    mask = g.n.add_elementwise(
        ids, g.constant([[config["image_token_index"]]], np.int32), trt.ElementWiseOperation.EQUAL
    ).get_output(0)
    mask = g.reshape(mask, (1, capacity, 1))
    x = g.n.add_select(mask, g.constant(np.zeros((1, 1, h), np.float32)), x).get_output(0)
    rope = c.get("rope_parameters") or {"rope_theta": c.get("rope_theta", 10000)}
    inv = 1 / (np.float32(rope["rope_theta"]) ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    angles = np.arange(capacity, dtype=np.float32)[:, None] * inv[None]
    cos = g.constant(np.cos(np.concatenate([angles, angles], -1))[None, :, None])
    sin = g.constant(np.sin(np.concatenate([angles, angles], -1))[None, :, None])
    causal = g.constant(np.triu(np.full((1, 1, capacity, capacity), -1e30, np.float32), 1))
    layers = [layer for _, layer in config["deepstack_layer_map"]] + config["spatial_target_layers"]
    features = {i: g.n.add_input(f"features_{i}", trt.float32, (count, h)) for i in layers}

    def rotate(value, nheads):
        value = g.reshape(value, (1, capacity, nheads, dim))
        first = g.slice(value, (0, 0, 0, 0), (1, capacity, nheads, dim // 2))
        second = g.slice(value, (0, 0, 0, dim // 2), (1, capacity, nheads, dim // 2))
        return g.reshape(
            g.add(g.mul(value, cos), g.mul(g.cat([g.mul(second, -1), first], 3), sin)),
            (1, capacity, nheads * dim),
        )

    for i in range(c["num_hidden_layers"]):
        if i in features:
            visual = g.n.add_gather(features[i], positions, 0).get_output(0)
            x = g.add(
                x,
                g.n.add_select(
                    mask, visual, g.constant(np.zeros((1, 1, h), np.float32))
                ).get_output(0),
            )
        b = f"{p}.layers.{i}"
        y = g.rms(x, b + ".input_layernorm", c["rms_norm_eps"])
        q = rotate(g.linear(y, b + ".self_attn.q_proj", False), heads)
        k = rotate(g.linear(y, b + ".self_attn.k_proj", False), kv)
        v = g.linear(y, b + ".self_attn.v_proj", False)
        y = g.linear(
            g.attention(q, k, v, heads, kv, dim, causal, c["attention_multiplier"]),
            b + ".self_attn.o_proj",
            False,
        )
        x = g.add(x, g.mul(y, c["residual_multiplier"]))
        y = g.mlp(g.rms(x, b + ".post_attention_layernorm", c["rms_norm_eps"]), b + ".mlp")
        x = g.add(x, g.mul(y, c["residual_multiplier"]))
        if debug:
            g.output(x, f"text_layer_{i}")
    x = g.rms(x, p + ".norm", c["rms_norm_eps"])
    x = g.n.add_gather(x, last, 1).get_output(0)
    weight = g.reshape(embedding, (1, c["vocab_size"], h))
    logits = g.n.add_matrix_multiply(
        x, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    g.output(g.div(logits, c["logits_scaling"]), "logits")


def compile_engine(
    weights,
    config,
    mode,
    capacity=512,
    verbose=False,
    debug=False,
    precision="fp32",
    quant_ctx=None,
):
    """One engine; with ``precision`` bf16 its projections run as BF16 GEMMs and with
    ``quant_ctx`` (text engine) the decoder projections it lists run as FP8 GEMMs."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        quant_ctx.configure(options)
    g = Graph(network, weights, {"fp32": trt.float32, "bf16": trt.bfloat16}[precision], quant_ctx)
    if mode == "vision":
        vision(g, config, debug)
    elif mode == "text":
        text(g, config, capacity, debug)
    else:
        raise ValueError("granite4_vision unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"granite4_vision {mode} TensorRT build failed")
    return bytes(plan)


def load_weights(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())
    shard_names = {}
    for name, shard in index["weight_map"].items():
        if Path(shard).name != shard:
            raise ValueError("granite4_vision unsafe checkpoint shard")
        shard_names.setdefault(shard, set()).add(name)

    weights = {}
    for shard, assigned in sorted(shard_names.items()):
        tensors = load_file(root / shard)
        if tensors.keys() != assigned:
            raise ValueError(f"granite4_vision checkpoint index disagrees with shard {shard}")
        for name, value in tensors.items():
            normalized = name.replace("model.vision_tower.vision_model.", "model.vision_tower.")
            if normalized in weights:
                raise ValueError(
                    f"granite4_vision duplicate normalized checkpoint tensor {normalized}"
                )
            weights[normalized] = value
    return weights


def validate_tokenizer(description, vocab_size, image_token_id):
    model = description["model"]
    if (
        model["type"] != "BPE"
        or model["unk_token"] is not None
        or model.get("dropout") is not None
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or model.get("byte_fallback")
        or model.get("ignore_merges")
        or description["normalizer"] is not None
    ):
        raise ValueError("granite4_vision unsupported BPE model")
    pre = description.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers", [])
    if pre.get("type") != "Sequence" or len(steps) != 2:
        raise ValueError("granite4_vision unsupported pre-tokenizer")
    split, byte_level = steps
    if (
        split.get("type") != "Split"
        or split.get("behavior") != "Removed"
        or not split.get("invert")
        or not split.get("pattern", {}).get("Regex")
        or byte_level.get("type") != "ByteLevel"
        or byte_level.get("add_prefix_space")
        or byte_level.get("use_regex")
        or (description.get("decoder") or {}).get("type") != "ByteLevel"
    ):
        raise ValueError("granite4_vision unsupported byte-level tokenization")
    if any(not 0 <= token_id < vocab_size for token_id in model["vocab"].values()):
        raise ValueError("granite4_vision tokenizer ID exceeds the decoder vocabulary")
    added = description["added_tokens"]
    if any(
        not token["content"]
        or not 0 <= token["id"] < vocab_size
        or any(token[flag] for flag in ("single_word", "normalized", "lstrip", "rstrip"))
        for token in added
    ):
        raise ValueError("granite4_vision unsupported added-token policy")
    if not any(token["content"] == "<image>" and token["id"] == image_token_id for token in added):
        raise ValueError("granite4_vision tokenizer image marker must match the decoder")


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("granite4_vision does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("granite4_vision does not support max_prefill_tokens")
    if (
        request.task not in {"images_text_to_text", "vision_language_generation"}
        or request.precision not in ("bf16", "fp32")
        or request.backend != "trt"
    ):
        raise ValueError(
            "granite4_vision requires an image-conditioned text Task, BF16 or FP32 and backend=trt"
        )
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"granite4_vision does not support {field}")
    if request.image_height not in (None, 384) or request.image_width not in (None, 384):
        raise ValueError("granite4_vision uses 384x384 images")
    if request.max_sequence_length not in (None, 512):
        raise ValueError("granite4_vision uses a 512-token profile")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"granite4_vision quantization must be none or fp8, not {quantization!r}")
    if quantization != "none" and request.precision != "bf16":
        raise ValueError("granite4_vision quantization requires precision bf16")
    from PIL import Image
    from transformers import Granite4VisionConfig, Granite4VisionProcessor

    root = Path(request.model_dir)
    c = Granite4VisionConfig.from_pretrained(root, local_files_only=True).to_dict()
    if (
        c["model_type"] != "granite4_vision"
        or c["vision_feature_select_strategy"] != "full"
        or c["downsample_rate"] != "4/8"
    ):
        raise ValueError("granite4_vision unsupported visual geometry")
    if (
        c["vision_config"]["image_size"] != 384
        or c["vision_config"]["patch_size"] != 16
        or c["vision_config"]["hidden_act"] != "gelu_pytorch_tanh"
        or c["text_config"]["hidden_act"] != "silu"
        or not c["tie_word_embeddings"]
        or c["text_config"].get("attention_bias", False)
        or c["text_config"].get("mlp_bias", False)
        or c["deepstack_layer_map"] != [(-19, 9), (-13, 6), (-7, 3), (-1, 0)]
        or c["spatial_target_layers"] != [12, 15, 18, 21]
        or c["spatial_vision_layer"] != -1
        or c["qformer_config"]["hidden_act"] != "gelu"
        or c["qformer_config"]["hidden_size"] != c["vision_config"]["hidden_size"]
        or c["qformer_config"]["use_qformer_text_input"]
        or c["image_token_index"] != 100266
        or c["text_config"].get("eos_token_id") != 100257
        or c["text_config"].get("vocab_size") != 100352
    ):
        raise ValueError("granite4_vision unsupported projector or decoder profile")
    rope = c["text_config"].get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError("granite4_vision supports default RoPE")
    processor = Granite4VisionProcessor.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    image_config = processor.image_processor.to_dict()
    image_config["image_mean"] = list(image_config["image_mean"])
    image_config["image_std"] = list(image_config["image_std"])
    if any(
        image_config.get(k) != v
        for k, v in {
            "size": {"height": 384, "width": 384},
            "crop_size": {"height": 384, "width": 384},
            "do_resize": True,
            "do_center_crop": True,
            "do_rescale": True,
            "do_normalize": True,
            "resample": 3,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "rescale_factor": 1 / 255,
        }.items()
    ):
        raise ValueError("granite4_vision unsupported image preprocessing")
    tokenizer = processor.tokenizer.backend_tokenizer.to_str().encode()
    validate_tokenizer(
        json.loads(tokenizer), c["text_config"]["vocab_size"], c["image_token_index"]
    )
    prepared_image = processor(
        text=processor.image_token, images=Image.new("RGB", (384, 384)), return_tensors="np"
    )
    if np.count_nonzero(prepared_image["input_ids"] == c["image_token_index"]) != 300:
        raise ValueError("granite4_vision requires exactly 300 image placeholders")
    if prepared_image["pixel_values"].shape[-4:] != (2, 3, 384, 384):
        raise ValueError("granite4_vision requires a global image and one 384x384 tile")
    writer.set_header(family="granite4_vision", task=request.task, backend=request.backend)
    weights = load_weights(root)
    quant_ctx = None
    if quantization != "none":
        from .quantization import LANGUAGE, decoder_quantization

        quant_ctx = decoder_quantization(
            c["text_config"], weights[LANGUAGE + "norm.weight"], quantization
        )
    for mode in ("vision", "text"):
        writer.add_bytes(
            mode + ".plan",
            compile_engine(
                weights,
                c,
                mode,
                verbose=request.verbose,
                precision=request.precision,
                quant_ctx=quant_ctx if mode == "text" else None,
            ),
        )
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            capacity=512,
            image_size=384,
            hidden_size=c["text_config"]["hidden_size"],
            vocab_size=c["text_config"]["vocab_size"],
            image_token_id=c["image_token_index"],
            image_tokens=300,
            eos_token_id=c["text_config"]["eos_token_id"],
            feature_layers=[layer for _, layer in c["deepstack_layer_map"]]
            + c["spatial_target_layers"],
            image_mean=processor.image_processor.image_mean,
            image_std=processor.image_processor.image_std,
        ),
    )
