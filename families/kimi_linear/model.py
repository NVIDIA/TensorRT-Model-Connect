# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP16 Kimi Linear with FP32 recurrent state, statistics, and routing."""

import gc
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import tensorrt as trt

from .tokenizer import export_tokenizer


def _shard_path(directory: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Kimi shard names must be relative snapshot paths")
    relative = Path(name)
    if relative.is_absolute() or any(part in (".", "..") for part in name.split("/")):
        raise ValueError("Kimi shard names must stay inside the snapshot")
    root = directory.resolve(strict=True)
    candidate = root / relative
    resolved = candidate.resolve(strict=True)
    if resolved.is_relative_to(root) and resolved.is_file():
        return candidate
    # Hub snapshots intentionally link into the same repository's cache blobs.
    repository = root.parent.parent
    blobs = repository / "blobs"
    if (
        root.parent.name == "snapshots"
        and repository.name.startswith("models--")
        and not blobs.is_symlink()
        and blobs.is_dir()
        and resolved.is_relative_to(blobs.resolve(strict=True))
        and resolved.is_file()
    ):
        return candidate
    raise ValueError("Kimi shard resolves outside its snapshot and repository cache")


class Weights:
    def __init__(self, directory, stack):
        from safetensors import safe_open

        self.index = json.loads((directory / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.files = {
            name: stack.enter_context(
                safe_open(str(_shard_path(directory, name)), framework="pt", device="cpu")
            )
            for name in set(self.index.values())
        }

    def shape(self, name):
        return tuple(self.files[self.index[name]].get_slice(name).get_shape())

    def read(self, name, dtype=np.float16):
        import torch

        value = self.files[self.index[name]].get_tensor(name)
        return value.to(torch.float16 if dtype == np.float16 else torch.float32).numpy()


class Graph:
    def __init__(self, weights, cfg, logger):
        self.weights, self.cfg, self.logger = weights, cfg, logger
        self.builder = trt.Builder(logger)
        self.net = self.builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )

    def const(self, value, dtype=np.float16):
        value = np.ascontiguousarray(value, dtype=dtype)
        return self.net.add_constant(value.shape, value).get_output(0)

    def cast(self, x, dtype):
        return self.net.add_cast(x, dtype).get_output(0)

    def op(self, a, b, kind):
        return self.net.add_elementwise(a, b, kind).get_output(0)

    def add(self, a, b):
        return self.op(a, b, trt.ElementWiseOperation.SUM)

    def mul(self, a, b):
        return self.op(a, b, trt.ElementWiseOperation.PROD)

    def reshape(self, x, shape):
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def reduce(self, x, kind, axes, keep=True):
        return self.net.add_reduce(x, kind, axes, keep).get_output(0)

    def unary(self, x, kind):
        return self.net.add_unary(x, kind).get_output(0)

    def sigmoid(self, x):
        return self.net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)

    def silu(self, x):
        half = x.dtype == trt.float16
        value = self.cast(x, trt.float32) if half else x
        result = self.mul(value, self.sigmoid(value))
        return self.cast(result, trt.float16) if half else result

    def linear(self, x, name, router=False, *, fp32_accumulation=False):
        value = self.weights.read(name + ".weight")
        use_fp32 = router or fp32_accumulation
        if use_fp32:
            x = self.cast(x, trt.float32)
        projected = self.net.add_matrix_multiply(
            x,
            trt.MatrixOperation.NONE,
            self.const(value, np.float32 if use_fp32 else np.float16),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        return self.cast(projected, trt.float16) if fp32_accumulation else projected

    def normalize(self, x, eps):
        value = self.cast(x, trt.float32)
        average = self.reduce(
            self.mul(value, value), trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1)
        )
        root = self.unary(
            self.add(average, self.const(np.full((1,) * len(x.shape), eps), np.float32)),
            trt.UnaryOperation.SQRT,
        )
        return self.op(value, root, trt.ElementWiseOperation.DIV)

    def norm(self, x, name, eps=None):
        value = self.cast(
            self.normalize(x, self.cfg["rms_norm_eps"] if eps is None else eps), trt.float16
        )
        weight = self.weights.read(name + ".weight").reshape(
            (1,) * (len(x.shape) - 1) + (int(x.shape[-1]),)
        )
        return self.mul(value, self.const(weight))

    def dense(self, hidden, name):
        return self.linear(
            self.mul(
                self.silu(self.linear(hidden, name + ".gate_proj")),
                self.linear(hidden, name + ".up_proj"),
            ),
            name + ".down_proj",
        )

    def output(self, value, name):
        value.name = name
        self.net.mark_output(value)

    def save(self, stream):
        options = self.builder.create_builder_config()
        options.builder_optimization_level = 3
        options.clear_flag(trt.BuilderFlag.TF32)
        # Keep serialization bounded to the current engine. The caller releases
        # this graph before loading the next layer's weights.
        plan = self.builder.build_serialized_network(self.net, options)
        if plan is None:
            raise RuntimeError("Kimi Linear engine build failed")
        stream.write(memoryview(plan))

    def kda(self, hidden, prefix):
        net, cfg = self.net, self.cfg
        linear = cfg["linear_attn_config"]
        heads, dim, kernel = (
            linear[k] for k in ("num_heads", "head_dim", "short_conv_kernel_size")
        )
        channels = heads * dim
        vectors = []
        for kind in ("q", "k", "v"):
            # Preserve projection accuracy before rounding to the FP16 convolution taps.
            projected = self.linear(hidden, prefix + f".{kind}_proj", fp32_accumulation=True)
            projected = self.reshape(projected, (channels, 1))
            history = net.add_input(f"conv_{kind}", trt.float16, (channels, kernel - 1))
            joined = net.add_concatenation([history, projected])
            joined.axis = 1
            taps = joined.get_output(0)
            present = net.add_slice(taps, (0, 1), (channels, kernel - 1), (1, 1)).get_output(0)
            self.output(present, f"present_conv_{kind}")
            weight = self.weights.read(prefix + f".{kind}_conv1d.weight").reshape(channels, kernel)
            filtered = self.reduce(
                self.mul(self.cast(taps, trt.float32), self.const(weight, np.float32)),
                trt.ReduceOperation.SUM,
                2,
                False,
            )
            vectors.append(self.reshape(self.cast(self.silu(filtered), trt.float16), (heads, dim)))
        query, key, value = [self.cast(x, trt.float32) for x in vectors]

        def l2norm(x):
            squared = self.reduce(self.mul(x, x), trt.ReduceOperation.SUM, 2)
            root = self.unary(
                self.add(squared, self.const([[1e-6]], np.float32)), trt.UnaryOperation.SQRT
            )
            return self.op(x, root, trt.ElementWiseOperation.DIV)

        query = self.mul(l2norm(query), self.const([[dim**-0.5]], np.float32))
        key = l2norm(key)
        gate = self.linear(self.linear(hidden, prefix + ".f_a_proj"), prefix + ".f_b_proj")
        gate = self.reshape(self.cast(gate, trt.float32), (heads, dim))
        # These parameters are explicitly FP32 in the pinned reference module.
        bias = self.weights.read(prefix + ".dt_bias", np.float32).reshape(heads, dim)
        decay_rate = np.exp(self.weights.read(prefix + ".A_log", np.float32)).reshape(heads, 1)
        softplus = net.add_activation(
            self.add(gate, self.const(bias, np.float32)), trt.ActivationType.SOFTPLUS
        )
        softplus.alpha = 1.0
        softplus.beta = 1.0
        log_gate = self.mul(self.const(-decay_rate, np.float32), softplus.get_output(0))
        decay = self.unary(log_gate, trt.UnaryOperation.EXP)
        state = net.add_input("state", trt.float32, (heads, dim, dim))
        state = self.mul(state, self.reshape(decay, (heads, dim, 1)))
        predicted = self.reduce(
            self.mul(state, self.reshape(key, (heads, dim, 1))), trt.ReduceOperation.SUM, 2, False
        )
        beta = self.reshape(
            self.sigmoid(self.cast(self.linear(hidden, prefix + ".b_proj"), trt.float32)),
            (heads, 1),
        )
        innovation = self.mul(self.op(value, predicted, trt.ElementWiseOperation.SUB), beta)
        state = self.add(
            state,
            self.mul(self.reshape(key, (heads, dim, 1)), self.reshape(innovation, (heads, 1, dim))),
        )
        self.output(state, "present_state")
        attended = self.reduce(
            self.mul(state, self.reshape(query, (heads, dim, 1))), trt.ReduceOperation.SUM, 2, False
        )
        attended = self.cast(attended, trt.float16)
        normalized = self.normalize(attended, cfg["rms_norm_eps"])
        norm_weight = self.weights.read(prefix + ".o_norm.weight").reshape(1, dim)
        normalized = self.mul(normalized, self.const(norm_weight, np.float32))
        gate = self.linear(self.linear(hidden, prefix + ".g_a_proj"), prefix + ".g_b_proj")
        gate = self.reshape(self.sigmoid(self.cast(gate, trt.float32)), (heads, dim))
        result = self.reshape(self.cast(self.mul(normalized, gate), trt.float16), (1, channels))
        return self.linear(result, prefix + ".o_proj")

    def mla(self, hidden, prefix, length):
        net, cfg = self.net, self.cfg
        heads, nope, rotary, value_dim = (
            cfg[k]
            for k in ("num_attention_heads", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
        )
        dim, rank = nope + rotary, cfg["kv_lora_rank"]
        position = net.add_input("position", trt.int32, (1,))
        query = self.reshape(self.linear(hidden, prefix + ".q_proj"), (1, heads, 1, dim))
        compressed = self.linear(hidden, prefix + ".kv_a_proj_with_mqa")
        latent = net.add_slice(compressed, (0, 0), (1, rank), (1, 1)).get_output(0)
        k_rot = self.reshape(
            net.add_slice(compressed, (0, rank), (1, rotary), (1, 1)).get_output(0),
            (1, 1, 1, rotary),
        )
        # MLA's compressed-KV RMSNorm uses its constructor's 1e-6 default.
        expanded = self.reshape(
            self.linear(
                self.norm(latent, prefix + ".kv_a_layernorm", eps=1e-6), prefix + ".kv_b_proj"
            ),
            (1, heads, 1, nope + value_dim),
        )
        k_pass = net.add_slice(
            expanded, (0, 0, 0, 0), (1, heads, 1, nope), (1, 1, 1, 1)
        ).get_output(0)
        value = net.add_slice(
            expanded, (0, 0, 0, nope), (1, heads, 1, value_dim), (1, 1, 1, 1)
        ).get_output(0)
        # Kimi MLA is NoPE: its final key/query components are not rotated.
        repeated = self.add(k_rot, self.const(np.zeros((1, heads, 1, rotary))))
        joined = net.add_concatenation([k_pass, repeated])
        joined.axis = 3
        key = joined.get_output(0)
        old_k = net.add_input("cache_k", trt.float16, (1, heads, length, dim))
        old_v = net.add_input("cache_v", trt.float16, (1, heads, length, value_dim))
        indices = self.const(np.arange(length), np.int32)
        write = self.reshape(
            self.op(indices, position, trt.ElementWiseOperation.EQUAL), (1, 1, length, 1)
        )
        key, value = [
            net.add_select(write, new, old).get_output(0)
            for new, old in ((key, old_k), (value, old_v))
        ]
        self.output(key, "present_k")
        self.output(value, "present_v")
        scores = net.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = self.cast(
            self.mul(
                self.cast(scores, trt.float32),
                self.const(np.full((1, 1, 1, 1), dim**-0.5), np.float32),
            ),
            trt.float16,
        )
        future = self.reshape(
            self.op(indices, position, trt.ElementWiseOperation.GREATER), (1, 1, 1, length)
        )
        scores = net.add_select(
            future, self.const(np.full((1, 1, 1, 1), -65504)), scores
        ).get_output(0)
        probability = net.add_softmax(self.cast(scores, trt.float32))
        probability.axes = 8
        attended = net.add_matrix_multiply(
            self.cast(probability.get_output(0), trt.float16),
            trt.MatrixOperation.NONE,
            value,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        return self.linear(self.reshape(attended, (1, heads * value_dim)), prefix + ".o_proj")

    def moe(self, hidden, prefix):
        net, cfg = self.net, self.cfg
        experts, top, middle, width = (
            cfg[k]
            for k in (
                "num_experts",
                "num_experts_per_token",
                "moe_intermediate_size",
                "hidden_size",
            )
        )
        probability = self.sigmoid(self.linear(hidden, prefix + ".gate", router=True))
        bias = self.weights.read(prefix + ".gate.e_score_correction_bias").reshape(1, experts)
        # The reference adds the correction in place through a view of scores;
        # the corrected scores therefore also supply the routing weights.
        corrected = self.add(probability, self.const(bias, np.float32))
        ids = self.reshape(
            net.add_topk(corrected, trt.TopKOperation.MAX, top, 2).get_output(1), (top,)
        )
        scores = net.add_gather(corrected, ids, 1).get_output(0)
        if top > 1:
            total = self.add(
                self.reduce(scores, trt.ReduceOperation.SUM, 2), self.const([[1e-20]], np.float32)
            )
            scores = self.op(scores, total, trt.ElementWiseOperation.DIV)
        scores = self.reshape(
            self.mul(scores, self.const([[cfg["routed_scaling_factor"]]], np.float32)),
            (top, 1, 1),
        )
        up = np.empty((experts, 2 * middle, width), np.float16)
        down = np.empty((experts, width, middle), np.float16)
        for expert in range(experts):
            name = prefix + f".experts.{expert}"
            up[expert, :middle] = self.weights.read(name + ".w1.weight")
            up[expert, middle:] = self.weights.read(name + ".w3.weight")
            down[expert] = self.weights.read(name + ".w2.weight")
        up = net.add_gather(self.const(up), ids, 0).get_output(0)
        down = net.add_gather(self.const(down), ids, 0).get_output(0)
        projected = net.add_matrix_multiply(
            self.reshape(hidden, (1, 1, width)),
            trt.MatrixOperation.NONE,
            up,
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        gate = net.add_slice(projected, (0, 0, 0), (top, 1, middle), (1, 1, 1)).get_output(0)
        value = net.add_slice(projected, (0, 0, middle), (top, 1, middle), (1, 1, 1)).get_output(0)
        result = net.add_matrix_multiply(
            self.mul(self.silu(gate), value),
            trt.MatrixOperation.NONE,
            down,
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        merged = self.cast(
            self.reduce(
                self.mul(self.cast(result, trt.float32), scores), trt.ReduceOperation.SUM, 1, False
            ),
            trt.float16,
        )
        return self.add(merged, self.dense(hidden, prefix + ".shared_experts"))


def build(request, writer):
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Kimi Linear requires text_continuation with backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("kimi_linear does not support dynamic_kv_cache")
    if (
        request.precision != "fp16"
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.dynamic_kv_cache
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "Kimi Linear supports one FP16 sequence with FP32 recurrent state"
        )
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("kimi_linear does not support max_prefill_tokens")
    directory = Path(request.model_dir)
    cfg = json.loads((directory / "config.json").read_text())
    linear = cfg["linear_attn_config"]
    if (
        cfg["model_type"] != "kimi_linear"
        or cfg["hidden_act"] != "silu"
        or not cfg["mla_use_nope"]
        or cfg["q_lora_rank"] is not None
        or cfg["num_shared_experts"] != 1
        or cfg["num_expert_group"] != 1
        or cfg["topk_group"] != 1
        or cfg["moe_router_activation_func"] != "sigmoid"
        or not cfg["moe_renormalize"]
        or cfg["first_k_dense_replace"] != 1
        or cfg["moe_layer_freq"] != 1
        or cfg["num_nextn_predict_layers"]
        or cfg["num_attention_heads"] != cfg["num_key_value_heads"]
        or linear["num_heads"] != cfg["num_attention_heads"]
        or cfg["rope_scaling"]
    ):
        raise ValueError("Unsupported Kimi Linear routing or hybrid attention configuration")
    if cfg["num_hidden_layers"] < 1:
        raise ValueError("Kimi Linear requires at least one hidden layer")
    full, recurrent = set(linear["full_attn_layers"]), set(linear["kda_layers"])
    if full & recurrent or full | recurrent != set(range(1, cfg["num_hidden_layers"] + 1)):
        raise ValueError("Kimi Linear attention layer assignments must form a complete partition")
    length = request.max_sequence_length or 128
    if not 2 <= length <= min(512, cfg["model_max_length"]):
        raise ValueError("Kimi Linear fixed KV profile must be in [2, 512]")
    if not 2 <= linear["short_conv_kernel_size"] <= 16:
        raise ValueError("Kimi convolution kernel must be in [2, 16]")
    if type(cfg["eos_token_id"]) is not int or not 0 <= cfg["eos_token_id"] < cfg["vocab_size"]:
        raise ValueError("Kimi EOS ID must be an in-range integer")
    dimensions = {
        "layers": (cfg["num_hidden_layers"], 128),
        "heads": (cfg["num_attention_heads"], 128),
        "head_dim": (linear["head_dim"], 256),
        "hidden_size": (cfg["hidden_size"], 65536),
        "key_dim": (cfg["qk_nope_head_dim"] + cfg["qk_rope_head_dim"], 512),
        "value_dim": (cfg["v_head_dim"], 512),
    }
    for name, (value, maximum) in dimensions.items():
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"Invalid Kimi runtime dimension: {name}")
    if type(cfg["vocab_size"]) is not int or not 1 <= cfg["vocab_size"] <= 2147483647:
        raise ValueError("Invalid Kimi vocabulary size")
    kinds = ["mla" if i + 1 in full else "kda" for i in range(cfg["num_hidden_layers"])]
    tokenizer = export_tokenizer(directory)
    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    writer.set_header(family="kimi_linear", task=request.task, backend=request.backend)
    writer.add_json("tokenizer.json", tokenizer)
    with ExitStack() as stack:
        weights = Weights(directory, stack)
        if weights.shape("lm_head.weight") != (cfg["vocab_size"], cfg["hidden_size"]):
            raise ValueError("Kimi lm_head.weight must match the vocabulary and hidden width")
        if weights.shape("model.embed_tokens.weight") != (cfg["vocab_size"], cfg["hidden_size"]):
            raise ValueError("Kimi embedding must match the vocabulary and hidden width")
        graph = Graph(weights, cfg, logger)
        token = graph.net.add_input("input_ids", trt.int32, (1,))
        graph.output(
            graph.net.add_gather(
                graph.const(weights.read("model.embed_tokens.weight")), token, 0
            ).get_output(0),
            "result",
        )
        with writer.open_section("embedding.plan") as section:
            graph.save(section)
        del token, graph
        gc.collect()
        for layer, kind in enumerate(kinds):
            graph = Graph(weights, cfg, logger)
            prefix = f"model.layers.{layer}"
            hidden = graph.net.add_input("hidden", trt.float16, (1, cfg["hidden_size"]))
            normal = graph.norm(hidden, prefix + ".input_layernorm")
            attention = (
                graph.mla(normal, prefix + ".self_attn", length)
                if kind == "mla"
                else graph.kda(normal, prefix + ".self_attn")
            )
            hidden = graph.add(hidden, attention)
            normal = graph.norm(hidden, prefix + ".post_attention_layernorm")
            feed_forward = (
                graph.dense(normal, prefix + ".mlp")
                if layer == 0
                else graph.moe(normal, prefix + ".block_sparse_moe")
            )
            graph.output(graph.add(hidden, feed_forward), "result")
            with writer.open_section(f"layer.{layer}.plan") as section:
                graph.save(section)
            del graph
            gc.collect()
        graph = Graph(weights, cfg, logger)
        hidden = graph.net.add_input("hidden", trt.float16, (1, cfg["hidden_size"]))
        graph.output(
            graph.cast(graph.linear(graph.norm(hidden, "model.norm"), "lm_head"), trt.float32),
            "logits",
        )
        with writer.open_section("head.plan") as section:
            graph.save(section)
    writer.add_json(
        "runtime.json",
        dict(
            sequence_length=length,
            layers=cfg["num_hidden_layers"],
            layer_types=kinds,
            hidden_size=cfg["hidden_size"],
            heads=cfg["num_attention_heads"],
            head_dim=linear["head_dim"],
            key_dim=cfg["qk_nope_head_dim"] + cfg["qk_rope_head_dim"],
            value_dim=cfg["v_head_dim"],
            conv_kernel=linear["short_conv_kernel_size"],
            vocab_size=cfg["vocab_size"],
            eos_ids=[cfg["eos_token_id"]],
        ),
    )
