# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32 GPT-2 conditioning, ERNIE joint DiT and Flux2 VAE decoder graphs."""

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt


class Graph:
    def __init__(self, network, weights, config, capacity):
        self.n, self.w, self.c, self.cap = network, weights, config, capacity
        self.constants = []

    def const(self, x, dtype=np.float32):
        x = np.ascontiguousarray(x, dtype=dtype)
        self.constants.append(x)
        return self.n.add_constant(x.shape, trt.Weights(x)).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def transpose(self, x, axes):
        layer = self.n.add_shuffle(x)
        layer.first_transpose = axes
        return layer.get_output(0)

    def add(self, x, y):
        return self.n.add_elementwise(x, y, trt.ElementWiseOperation.SUM).get_output(0)

    def mul(self, x, y):
        return self.n.add_elementwise(x, y, trt.ElementWiseOperation.PROD).get_output(0)

    def scalar(self, x, value):
        return self.const(np.full((1,) * len(x.shape), value))

    def cat(self, xs, axis):
        layer = self.n.add_concatenation(xs)
        layer.axis = axis
        return layer.get_output(0)

    def part(self, x, axis, start, count):
        offset, shape = [0] * len(x.shape), list(x.shape)
        offset[axis], shape[axis] = start, count
        return self.n.add_slice(x, offset, shape, [1] * len(shape)).get_output(0)

    def output(self, x, name):
        # An identity keeps output naming from renaming an input or shared edge.
        x = self.n.add_identity(x).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def linear(self, x, name, conv1d=False):
        w = self.w[name + ".weight"]
        w = w if conv1d else w.T
        rhs = self.const(w.reshape((1,) * (len(x.shape) - 2) + w.shape))
        y = self.n.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.NONE
        ).get_output(0)
        if name + ".bias" in self.w:
            y = self.add(
                y, self.const(self.w[name + ".bias"].reshape((1,) * (len(x.shape) - 1) + (-1,)))
            )
        return y

    def silu(self, x):
        return self.mul(x, self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0))

    def gelu(self, x, tanh=False):
        if not tanh:
            return self.n.add_activation(x, trt.ActivationType.GELU_ERF).get_output(0)
        cube = self.mul(self.mul(x, x), x)
        inner = self.mul(
            self.add(x, self.mul(cube, self.scalar(x, 0.044715))),
            self.scalar(x, np.sqrt(2 / np.pi)),
        )
        act = self.n.add_activation(inner, trt.ActivationType.TANH).get_output(0)
        return self.mul(self.mul(x, self.scalar(x, 0.5)), self.add(act, self.scalar(x, 1)))

    def norm(self, x, name=None, eps=1e-6, rms=False):
        shape = (1,) * (len(x.shape) - 1) + (x.shape[-1],)
        scale = self.w[name + ".weight"].reshape(shape) if name else np.ones(shape)
        if rms:
            square = self.mul(x, x)
            mean = self.n.add_reduce(
                square, trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True
            ).get_output(0)
            root = self.n.add_unary(
                self.add(mean, self.scalar(mean, eps)), trt.UnaryOperation.SQRT
            ).get_output(0)
            y = self.n.add_elementwise(x, root, trt.ElementWiseOperation.DIV).get_output(0)
            return self.mul(y, self.const(scale))
        bias = self.w.get(name + ".bias", np.zeros(x.shape[-1])) if name else np.zeros(x.shape[-1])
        layer = self.n.add_normalization(
            x, self.const(scale), self.const(bias.reshape(shape)), 1 << (len(x.shape) - 1)
        )
        layer.epsilon = eps
        return layer.get_output(0)

    def attention(self, q, k, v, mask=None):
        scores = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = self.mul(scores, self.scalar(scores, q.shape[-1] ** -0.5))
        if mask is not None:
            scores = self.add(scores, mask)
        softmax = self.n.add_softmax(scores)
        softmax.axes = 1 << (len(scores.shape) - 1)
        return self.n.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)

    def text(self):
        c, length = self.c, self.cap
        h, heads = c["n_embd"], c["n_head"]
        ids = self.n.add_input("input_ids", trt.int32, (1, length))
        x = self.n.add_gather(self.const(self.w["wte.weight"]), ids, 0).get_output(0)
        x = self.add(x, self.const(self.w["wpe.weight"][:length][None]))
        causal = np.triu(np.full((1, 1, length, length), -1e30, np.float32), 1)
        for index in range(c["n_layer"] - 1):
            p = f"h.{index}"
            norm = self.norm(x, p + ".ln_1", c["layer_norm_epsilon"])
            qkv = self.linear(norm, p + ".attn.c_attn", True)
            q, k, v = [
                self.reshape(
                    self.part(qkv, 2, j * h, h), (1, length, heads, h // heads), (0, 2, 1, 3)
                )
                for j in range(3)
            ]
            y = self.attention(q, k, v, self.const(causal))
            y = self.reshape(self.transpose(y, (0, 2, 1, 3)), (1, length, h))
            x = self.add(x, self.linear(y, p + ".attn.c_proj", True))
            y = self.norm(x, p + ".ln_2", c["layer_norm_epsilon"])
            y = self.gelu(self.linear(y, p + ".mlp.c_fc", True), tanh=True)
            x = self.add(x, self.linear(y, p + ".mlp.c_proj", True))
        self.output(x, "features")

    def conv(self, x, name, padding=0):
        w = self.w[name + ".weight"]
        layer = self.n.add_convolution_nd(
            x, w.shape[0], w.shape[-2:], trt.Weights(w), trt.Weights(self.w[name + ".bias"])
        )
        layer.padding_nd = (padding, padding)
        return layer.get_output(0)

    def dit(self):
        c, length, grid = self.c, self.cap, 4
        h, heads, count = c["hidden_size"], c["num_attention_heads"], grid * grid + length
        head = h // heads
        latent = self.n.add_input("latents", trt.float32, (1, 16, grid, grid))
        timestep = self.n.add_input("timestep", trt.float32, (1,))
        text = self.n.add_input("text", trt.float32, (1, length, h))
        text_mask = self.n.add_input("text_mask", trt.float32, (1, length))
        image = self.reshape(self.conv(latent, "x_embedder.proj"), (1, h, grid * grid), (0, 2, 1))
        x = self.cat([image, text], 1)
        frequencies = np.exp(-np.log(10000) * np.arange(h // 2, dtype=np.float32) / (h // 2))
        angles = self.mul(self.reshape(timestep, (1, 1)), self.const(frequencies[None]))
        time = self.cat(
            [
                self.n.add_unary(angles, trt.UnaryOperation.SIN).get_output(0),
                self.n.add_unary(angles, trt.UnaryOperation.COS).get_output(0),
            ],
            1,
        )
        time = self.linear(
            self.silu(self.linear(time, "time_embedding.linear_1")), "time_embedding.linear_2"
        )
        modulation = self.reshape(self.linear(self.silu(time), "adaLN_modulation.1"), (1, 1, 6 * h))
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = [
            self.part(modulation, 2, j * h, h) for j in range(6)
        ]
        # Tiny checkpoint axes (0, 2, 2) rotate four of eight head dimensions.
        yy, xx = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
        positions = np.zeros((1, count, 1, 4), np.float32)
        positions[0, : grid * grid, 0] = np.stack([yy, yy, xx, xx], -1).reshape(-1, 4)
        cos, sin = self.const(np.cos(positions)), self.const(np.sin(positions))
        mask = self.cat([self.const(np.ones((1, grid * grid))), text_mask], 1)
        mask = self.mul(self.add(mask, self.scalar(mask, -1)), self.scalar(mask, 1e30))
        mask = self.reshape(mask, (1, 1, 1, count))

        def rotary(q):
            rot, rest = self.part(q, 3, 0, 4), self.part(q, 3, 4, head - 4)
            half = self.cat(
                [self.mul(self.part(rot, 3, 2, 2), self.scalar(rot, -1)), self.part(rot, 3, 0, 2)],
                3,
            )
            return self.cat([self.add(self.mul(rot, cos), self.mul(half, sin)), rest], 3)

        for index in range(c["num_layers"]):
            p = f"layers.{index}"
            y = self.norm(x, p + ".adaLN_sa_ln", c["eps"], True)
            y = self.add(self.mul(y, self.add(scale_a, self.scalar(scale_a, 1))), shift_a)
            a = p + ".self_attention"
            q, k, v = [
                self.reshape(self.linear(y, a + name), (1, count, heads, head))
                for name in (".to_q", ".to_k", ".to_v")
            ]
            q = rotary(self.norm(q, a + ".norm_q", c["eps"], True))
            k = rotary(self.norm(k, a + ".norm_k", c["eps"], True))
            y = self.attention(
                self.transpose(q, (0, 2, 1, 3)),
                self.transpose(k, (0, 2, 1, 3)),
                self.transpose(v, (0, 2, 1, 3)),
                mask,
            )
            y = self.reshape(self.transpose(y, (0, 2, 1, 3)), (1, count, h))
            x = self.add(x, self.mul(gate_a, self.linear(y, a + ".to_out.0")))
            y = self.norm(x, p + ".adaLN_mlp_ln", c["eps"], True)
            y = self.add(self.mul(y, self.add(scale_m, self.scalar(scale_m, 1))), shift_m)
            y = self.mul(
                self.linear(y, p + ".mlp.up_proj"), self.gelu(self.linear(y, p + ".mlp.gate_proj"))
            )
            x = self.add(x, self.mul(gate_m, self.linear(y, p + ".mlp.linear_fc2")))
        self.output(x, "joint_hidden")
        scale_shift = self.reshape(self.linear(time, "final_norm.linear"), (1, 1, 2 * h))
        scale, shift = self.part(scale_shift, 2, 0, h), self.part(scale_shift, 2, h, h)
        y = self.add(
            self.mul(self.norm(x, eps=c["eps"]), self.add(scale, self.scalar(scale, 1))), shift
        )
        y = self.linear(self.part(y, 1, 0, grid * grid), "final_linear")
        self.output(self.reshape(y, (1, grid, grid, 16), (0, 3, 1, 2)), "noise")

    def group_norm(self, x, name):
        b, c, h, w = x.shape
        groups = self.c["norm_num_groups"]
        grouped = self.reshape(x, (b, groups, c // groups, h, w))
        # Center before reducing squared deviations. Repeated VAE residual
        # blocks amplify the cancellation error of E[x*x] - E[x]*E[x].
        mean = self.n.add_reduce(grouped, trt.ReduceOperation.AVG, 28, True).get_output(0)
        centered = self.n.add_elementwise(grouped, mean, trt.ElementWiseOperation.SUB).get_output(0)
        variance = self.n.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, 28, True
        ).get_output(0)
        root = self.n.add_unary(
            self.add(variance, self.scalar(variance, 1e-6)), trt.UnaryOperation.SQRT
        ).get_output(0)
        normalized = self.n.add_elementwise(
            centered, root, trt.ElementWiseOperation.DIV
        ).get_output(0)
        y = self.reshape(normalized, tuple(x.shape))
        return self.add(
            self.mul(y, self.const(self.w[name + ".weight"].reshape(1, -1, 1, 1))),
            self.const(self.w[name + ".bias"].reshape(1, -1, 1, 1)),
        )

    def resnet(self, x, p):
        y = self.conv(self.silu(self.group_norm(x, p + ".norm1")), p + ".conv1", 1)
        y = self.conv(self.silu(self.group_norm(y, p + ".norm2")), p + ".conv2", 1)
        if p + ".conv_shortcut.weight" in self.w:
            x = self.conv(x, p + ".conv_shortcut")
        return self.add(x, y)

    def decode(self):
        x = self.n.add_input("latents", trt.float32, (1, 16, 4, 4))
        std = np.sqrt(self.w["bn.running_var"] + np.float32(1e-5))
        x = self.add(
            self.mul(x, self.const(std.reshape(1, 16, 1, 1))),
            self.const(self.w["bn.running_mean"].reshape(1, 16, 1, 1)),
        )
        x = self.reshape(
            self.transpose(self.reshape(x, (1, 4, 2, 2, 4, 4)), (0, 1, 4, 2, 5, 3)), (1, 4, 8, 8)
        )
        self.output(x, "vae_latents")
        x = self.conv(self.conv(x, "post_quant_conv"), "decoder.conv_in", 1)
        x = self.resnet(x, "decoder.mid_block.resnets.0")
        p = "decoder.mid_block.attentions.0"
        y = self.group_norm(x, p + ".group_norm")
        b, c, h, w = y.shape
        y = self.reshape(self.transpose(y, (0, 2, 3, 1)), (b, h * w, c))
        q, k, v = [self.linear(y, p + s) for s in (".to_q", ".to_k", ".to_v")]
        y = self.linear(self.attention(q, k, v), p + ".to_out.0")
        x = self.add(x, self.reshape(y, (b, h, w, c), (0, 3, 1, 2)))
        x = self.resnet(x, "decoder.mid_block.resnets.1")
        for level in range(len(self.c["up_block_types"])):
            for block in range(self.c["layers_per_block"] + 1):
                x = self.resnet(x, f"decoder.up_blocks.{level}.resnets.{block}")
            if level + 1 < len(self.c["up_block_types"]):
                resize = self.n.add_resize(x)
                resize.resize_mode = trt.InterpolationMode.NEAREST
                resize.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
                resize.nearest_rounding = trt.ResizeRoundMode.FLOOR
                resize.shape = (1, x.shape[1], x.shape[2] * 2, x.shape[3] * 2)
                x = self.conv(
                    resize.get_output(0), f"decoder.up_blocks.{level}.upsamplers.0.conv", 1
                )
        x = self.conv(self.silu(self.group_norm(x, "decoder.conv_norm_out")), "decoder.conv_out", 1)
        self.output(x, "decoded")
        clip = self.n.add_activation(x, trt.ActivationType.CLIP)
        clip.alpha, clip.beta = -1, 1
        x = self.mul(self.add(clip.get_output(0), self.scalar(x, 1)), self.scalar(x, 0.5))
        self.output(self.transpose(x, (0, 2, 3, 1)), "pixels")


def compile_engine(weights, config, capacity, mode, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, weights, config, capacity)
    getattr(graph, mode)()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"ernie_image {mode} engine build failed")
    return bytes(plan)


def validate_configs(text, dit, vae, scheduler):
    expected = (
        (
            text,
            {
                "model_type": "gpt2",
                "n_embd": 32,
                "n_head": 4,
                "n_layer": 2,
                "n_positions": 128,
                "activation_function": "gelu_new",
                "scale_attn_weights": True,
                "scale_attn_by_inverse_layer_idx": False,
                "reorder_and_upcast_attn": False,
                "add_cross_attention": False,
            },
        ),
        (
            dit,
            {
                "_class_name": "ErnieImageTransformer2DModel",
                "hidden_size": 32,
                "num_attention_heads": 4,
                "num_layers": 1,
                "in_channels": 16,
                "out_channels": 16,
                "patch_size": 1,
                "text_in_dim": 32,
                "rope_axes_dim": [0, 2, 2],
                "qk_layernorm": True,
            },
        ),
        (
            vae,
            {
                "_class_name": "AutoencoderKLFlux2",
                "latent_channels": 4,
                "out_channels": 3,
                "sample_size": 64,
                "patch_size": [2, 2],
                "use_post_quant_conv": True,
                "act_fn": "silu",
                "mid_block_add_attention": True,
            },
        ),
        (
            scheduler,
            {
                "_class_name": "FlowMatchEulerDiscreteScheduler",
                "num_train_timesteps": 1000,
                "shift": 1.0,
                "use_dynamic_shifting": False,
                "invert_sigmas": False,
                "stochastic_sampling": False,
                "use_karras_sigmas": False,
                "use_exponential_sigmas": False,
                "use_beta_sigmas": False,
                "shift_terminal": None,
            },
        ),
    )
    for config, fields in expected:
        for field, value in fields.items():
            if config.get(field, value) != value:
                raise ValueError(f"ernie_image unsupported {field}")
    if vae["up_block_types"] != ["UpDecoderBlock2D"] * 4:
        raise ValueError("ernie_image requires four plain VAE decoder blocks")


def runtime_tokenizer(root):
    from transformers import GPT2TokenizerFast

    # Transformers reconstructs GPT-2 BPE with no unknown-piece replacement.
    # Retain the effective tokenizer used by ErnieImagePipeline.
    tokenizer = GPT2TokenizerFast.from_pretrained(root / "tokenizer", local_files_only=True)
    return json.loads(tokenizer.backend_tokenizer.to_str())


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("ernie_image does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("ernie_image does not support max_prefill_tokens")
    if (
        request.task != "image_generation"
        or request.backend not in {"trt", "trt_rtx"}
        or request.precision != "fp32"
    ):
        raise ValueError("ernie_image supports FP32 image_generation on TensorRT")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("ernie_image supports batch one without parallel sharding")
    if (
        request.quantization not in {None, "none"}
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("ernie_image does not support quantization, mixed precision, MTP or video")
    if request.image_height not in {None, 64} or request.image_width not in {None, 64}:
        raise ValueError("ernie_image builds a 64x64 image profile")
    if request.max_sequence_length not in {None, 128}:
        raise ValueError("ernie_image text capacity is 128 tokens")
    root = Path(request.model_dir)
    text, dit, vae = [
        json.loads((root / p / "config.json").read_text())
        for p in ("text_encoder", "transformer", "vae")
    ]
    scheduler = json.loads((root / "scheduler/scheduler_config.json").read_text())
    validate_configs(text, dit, vae, scheduler)
    tokenizer = runtime_tokenizer(root)
    if tokenizer["model"]["type"] != "BPE" or tokenizer.get("normalizer") is not None:
        raise ValueError("ernie_image requires unnormalized byte-level BPE")
    writer.set_header(family="ernie_image", task=request.task, backend=request.backend)
    for component, config, mode, filename in (
        ("text_encoder", text, "text", "model.safetensors"),
        ("transformer", dit, "dit", "diffusion_pytorch_model.safetensors"),
        ("vae", vae, "decode", "diffusion_pytorch_model.safetensors"),
    ):
        writer.add_bytes(
            mode + ".plan",
            compile_engine(
                load_file(root / component / filename), config, 128, mode, request.verbose
            ),
        )
    writer.add_json("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "capacity": 128,
            "hidden_size": 32,
            "image_size": 64,
            "packed_channels": 16,
            "grid": 4,
        },
    )
