# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text-only T5Gemma 2 graphs, including joint decoder and encoder attention.

The graphs run in bf16 (default) or FP32 work tensors. The RMS-norm statistics, the attention
scores, mask and Softmax, and every engine input and output stay FP32. With
``--quantization fp8`` the MLP projections run as FP8 W8A8 (see ``quantization.py``)."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

# Graph precision -> TensorRT type of the work tensors.
WORK_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


def _rope_factor(params):
    kind = params.get("rope_type", params.get("type", "default"))
    if kind not in ("default", "linear"):
        raise NotImplementedError(f"Unsupported T5Gemma 2 rotary scaling: {kind}")
    theta = params["rope_theta"]
    factor = params.get("factor", 1) if kind == "linear" else 1
    if not np.isfinite(theta) or theta <= 0 or not np.isfinite(factor) or factor <= 0:
        raise ValueError("T5Gemma 2 rotary theta and scaling must be finite and positive")
    return factor


class Graph:
    def __init__(self, weights, config, length, verbose=False, precision="fp32", fp8_scales=None):
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        self.builder = trt.Builder(self.logger)
        self.net = self.builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        self.options = self.builder.create_builder_config()
        self.options.builder_optimization_level = 3
        self.options.clear_flag(trt.BuilderFlag.TF32)
        # Projection (``model.decoder.layers.N.mlp.up_proj``, ...) -> static FP8 input scale
        # of the projections that run as FP8 W8A8.
        self.fp8_scales = fp8_scales or {}
        if self.fp8_scales:
            # Quantized plans keep per-layer details, so the FP8 lowering can be inspected.
            self.options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        self.weights, self.cfg, self.length = weights, config, length
        self.work = WORK_TYPES[precision]
        # TensorRT borrows NumPy constant buffers until serialization returns.
        self.constants = []

    def constant(self, value, dtype=np.float32):
        """A constant; FP32 values become work-type constants unless ``dtype`` is ``None``
        (always FP32)."""
        if dtype is None:
            dtype = np.float32
        elif dtype is np.float32 and self.work == trt.bfloat16:
            import ml_dtypes

            array = np.ascontiguousarray(np.asarray(value, dtype=np.float32), ml_dtypes.bfloat16)
            self.constants.append(array)
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
            return self.net.add_constant(array.shape, weights).get_output(0)
        value = np.ascontiguousarray(np.asarray(value, dtype=dtype))
        self.constants.append(value)
        return self.net.add_constant(value.shape, value).get_output(0)

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.net.add_cast(x, dtype).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def binary(self, a, b, op=trt.ElementWiseOperation.SUM):
        return self.net.add_elementwise(a, b, op).get_output(0)

    def scale(self, x, scale):
        dtype = np.float32 if x.dtype == self.work else None
        value = self.constant(np.full((1,) * len(x.shape), scale), dtype)
        return self.binary(x, value, trt.ElementWiseOperation.PROD)

    def matmul(self, x, weight):
        return self.net.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def linear(self, x, name):
        return self.linear_group(x, [name])[0]

    def linear_group(self, x, names):
        """Projections of one input ``[rows, width]``. FP8 projections run as one per-row FP8
        MatMul followed by slices: TensorRT 11.5 fails to build sibling FP8 MatMuls that share
        one Quantize/Dequantize input and have per-row weight scales."""
        matrices = [self.weights[name + ".weight"] for name in names]
        scales = {self.fp8_scales.get(name) for name in names}
        if None in scales:
            if len(scales) > 1:
                raise ValueError(f"{names} share one input and must all be FP8 or all not")
            return [self.matmul(x, self.constant(matrix)) for matrix in matrices]
        if len(scales) != 1:
            raise ValueError(f"{names} share one input and must share one input scale")
        merged = self.matmul(
            self.fp8_input(x, scales.pop()), self.fp8_weight(np.concatenate(matrices, axis=0))
        )
        if len(names) == 1:
            return [merged]
        outputs, offset = [], 0
        for matrix in matrices:
            outputs.append(
                self.net.add_slice(
                    merged, (0, offset), (merged.shape[0], matrix.shape[0]), (1, 1)
                ).get_output(0)
            )
            offset += matrix.shape[0]
        return outputs

    def fp8_input(self, x, scale):
        """Quantize -> Dequantize of a GEMM input with its static per-tensor scale."""
        factor = self.constant(np.array([scale]), None)
        quantized = self.net.add_quantize(x, factor, trt.DataType.FP8).get_output(0)
        return self.net.add_dequantize(quantized, factor, self.work).get_output(0)

    def fp8_weight(self, matrix):
        """FP8 weight ``[out, in]`` with one scale per output row, dequantized to the work
        type."""
        from .quantization import quantize_fp8_weight

        packed, row_scale = quantize_fp8_weight(matrix)
        self.constants.append(packed)
        stored = self.net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        dequantize = self.net.add_dequantize(stored, self.constant(row_scale, None), self.work)
        dequantize.axis = 0
        return dequantize.get_output(0)

    def norm(self, x, name):
        # Statistics and the (1 + weight) product in FP32, as in the reference.
        x = self.cast(x, trt.float32)
        squared = self.binary(x, x, trt.ElementWiseOperation.PROD)
        mean = self.net.add_reduce(
            squared, trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True
        ).get_output(0)
        epsilon = self.constant(np.full((1,) * len(x.shape), self.cfg["rms_norm_eps"]), None)
        deviation = self.net.add_unary(
            self.binary(mean, epsilon), trt.UnaryOperation.SQRT
        ).get_output(0)
        normalized = self.binary(x, deviation, trt.ElementWiseOperation.DIV)
        weight = self.weights[name + ".weight"] + np.float32(1)
        weight = self.constant(weight.reshape((1,) * (len(x.shape) - 1) + (-1,)), None)
        return self.cast(self.binary(normalized, weight, trt.ElementWiseOperation.PROD), self.work)

    def heads(self, x, count):
        return self.reshape(x, (1, self.length, count, self.cfg["head_dim"]), (0, 2, 1, 3))

    def rope(self, x, kind):
        dim = self.cfg["head_dim"]
        params = self.cfg["rope_parameters"][kind]
        inv = params["rope_theta"] ** (-np.arange(0, dim, 2, dtype=np.float32) / dim)
        positions = np.arange(self.length, dtype=np.float32) / _rope_factor(params)
        angles = positions[:, None] * inv[None, :]
        angles = np.concatenate([angles, angles], axis=-1)[None, None]
        first = self.net.add_slice(
            x, (0, 0, 0, 0), (1, x.shape[1], self.length, dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        second = self.net.add_slice(
            x, (0, 0, 0, dim // 2), (1, x.shape[1], self.length, dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        rotated = self.net.add_concatenation([self.scale(second, -1), first])
        rotated.axis = 3
        return self.binary(
            self.binary(x, self.constant(np.cos(angles)), trt.ElementWiseOperation.PROD),
            self.binary(
                rotated.get_output(0), self.constant(np.sin(angles)), trt.ElementWiseOperation.PROD
            ),
        )

    def mask(self, valid, causal=False, sliding=False):
        n = self.length
        shape = (1, 1, 1, n)
        valid = self.reshape(self.net.add_cast(valid, trt.float32).get_output(0), shape)
        padding = self.scale(
            self.binary(self.constant(np.ones(shape), None), self.scale(valid, -1)), -1e9
        )
        distance = np.arange(n)[:, None] - np.arange(n)[None, :]
        allowed = distance >= 0 if causal else np.ones((n, n), bool)
        if sliding:
            allowed &= (
                (distance < self.cfg["sliding_window"])
                if causal
                else (
                    (distance < (self.cfg["sliding_window"] + 1) // 2)
                    & (-distance < self.cfg["sliding_window"] // 2 + 1)
                )
            )
        allowed = np.where(allowed, 0, -1e9).reshape(1, 1, n, n)
        return self.binary(self.constant(allowed, None), padding)

    def layer(self, x, prefix, kind, mask, memory=None):
        cfg = self.cfg
        n = self.length
        heads = cfg["num_attention_heads"]
        dim = cfg["head_dim"]
        source = self.norm(x, prefix + ".pre_self_attn_layernorm")
        attn = prefix + ".self_attn"
        query = self.norm(
            self.heads(self.linear(source, attn + ".q_proj"), heads), attn + ".q_norm"
        )
        key = self.norm(
            self.heads(self.linear(source, attn + ".k_proj"), cfg["num_key_value_heads"]),
            attn + ".k_norm",
        )
        value = self.heads(self.linear(source, attn + ".v_proj"), cfg["num_key_value_heads"])
        query, key = self.rope(query, kind), self.rope(key, kind)
        if memory is not None:
            cross_k = self.norm(
                self.heads(self.linear(memory, attn + ".k_proj"), cfg["num_key_value_heads"]),
                attn + ".k_norm",
            )
            cross_v = self.heads(self.linear(memory, attn + ".v_proj"), cfg["num_key_value_heads"])
            cat_k = self.net.add_concatenation([key, cross_k])
            cat_k.axis = 2
            cat_v = self.net.add_concatenation([value, cross_v])
            cat_v.axis = 2
            key, value = cat_k.get_output(0), cat_v.get_output(0)
        scores = self.net.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = self.cast(scores, trt.float32)
        scores = self.binary(self.scale(scores, cfg["query_pre_attn_scalar"] ** -0.5), mask)
        probabilities = self.net.add_softmax(scores)
        probabilities.axes = 8
        context = self.net.add_matrix_multiply(
            self.cast(probabilities.get_output(0), self.work),
            trt.MatrixOperation.NONE,
            value,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        shuffle = self.net.add_shuffle(context)
        shuffle.first_transpose = (0, 2, 1, 3)
        shuffle.reshape_dims = (n, heads * dim)
        result = self.norm(
            self.linear(shuffle.get_output(0), attn + ".o_proj"),
            prefix + ".post_self_attn_layernorm",
        )
        x = self.binary(x, result)
        source = self.norm(x, prefix + ".pre_feedforward_layernorm")
        gate, up = self.linear_group(
            source, [f"{prefix}.mlp.{role}_proj" for role in ("gate", "up")]
        )
        # Exact tanh approximation used by gelu_pytorch_tanh.
        cubic = self.binary(
            self.binary(gate, gate, trt.ElementWiseOperation.PROD),
            gate,
            trt.ElementWiseOperation.PROD,
        )
        inner = self.scale(self.binary(gate, self.scale(cubic, 0.044715)), np.sqrt(2 / np.pi))
        activated = self.net.add_activation(inner, trt.ActivationType.TANH).get_output(0)
        gate = self.binary(
            self.scale(gate, 0.5),
            self.binary(self.constant(np.ones((1, 1))), activated),
            trt.ElementWiseOperation.PROD,
        )
        hidden = self.binary(gate, up, trt.ElementWiseOperation.PROD)
        return self.binary(
            x,
            self.norm(
                self.linear(hidden, prefix + ".mlp.down_proj"),
                prefix + ".post_feedforward_layernorm",
            ),
        )

    def build(self, decoder=False):
        net = self.net
        n = self.length
        cfg = self.cfg
        width = cfg["hidden_size"]
        ids = net.add_input("input_ids", trt.int32, (n,))
        valid = net.add_input("attention_mask", trt.int32, (n,))
        # The embedding scale is applied to the FP32 table before it is rounded to the work type.
        table = self.weights["model.encoder.embed_tokens.weight"] * np.float32(np.sqrt(width))
        table[256000] = self.weights["model.encoder.embed_tokens.eoi_embedding"]
        hidden = net.add_gather(self.constant(table), ids, 0).get_output(0)
        memory = None
        if decoder:
            memory = self.cast(net.add_input("encoder_hidden", trt.float32, (n, width)), self.work)
        source_valid = net.add_input("encoder_mask", trt.int32, (n,)) if decoder else None
        masks = {}
        for kind in set(cfg["layer_types"]):
            masks[kind] = self.mask(valid, causal=decoder, sliding=kind == "sliding_attention")
            if decoder:
                merged = net.add_concatenation([masks[kind], self.mask(source_valid)])
                merged.axis = 3
                masks[kind] = merged.get_output(0)
        prefix = "model.decoder" if decoder else "model.encoder"
        for i, kind in enumerate(cfg["layer_types"]):
            hidden = self.layer(hidden, f"{prefix}.layers.{i}", kind, masks[kind], memory)
        hidden = self.norm(hidden, prefix + ".norm")
        if decoder:
            last = net.add_input("last_index", trt.int32, (1,))
            hidden = net.add_gather(hidden, last, 0).get_output(0)
            hidden = net.add_matrix_multiply(
                hidden,
                trt.MatrixOperation.NONE,
                self.constant(self.weights["model.encoder.embed_tokens.weight"]),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        hidden = self.cast(hidden, trt.float32)
        hidden.name = "logits" if decoder else "encoder_hidden"
        net.mark_output(hidden)
        plan = self.builder.build_serialized_network(net, self.options)
        if plan is None:
            raise RuntimeError("T5Gemma 2 TensorRT engine build failed")
        return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("t5gemma2 does not support dynamic_kv_cache")
    if request.backend != "trt" or request.task != "text_continuation":
        raise ValueError("T5Gemma 2 supports TensorRT encoder-decoder text generation")
    if (
        request.precision not in WORK_TYPES
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none", "fp8")
        or (request.quantization == "fp8" and request.precision != "bf16")
        or request.fp32_layers
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "T5Gemma 2 currently supports one bf16 (optionally FP8) or fp32 text request "
            "without dynamic KV caching"
        )
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("t5gemma2 does not support max_prefill_tokens")
    directory = Path(request.model_dir)
    cfg = json.loads((directory / "config.json").read_text())
    length = request.max_sequence_length or 64
    if cfg["model_type"] != "t5gemma2" or not 2 <= length <= 512:
        raise ValueError("Expected a T5Gemma 2 checkpoint and sequence profile in [2, 512]")
    enc, dec = cfg["encoder"]["text_config"], cfg["decoder"]
    for config in [enc, dec]:
        for kind in set(config["layer_types"]):
            _rope_factor(config["rope_parameters"][kind])
        if (
            config["hidden_activation"] != "gelu_pytorch_tanh"
            or config["attention_bias"]
            or config.get("attn_logit_softcapping")
            or config.get("final_logit_softcapping")
            or config["num_key_value_heads"] != 1
            or config["vocab_size"] != 262144
        ):
            raise NotImplementedError("Unsupported T5Gemma 2 attention or vocabulary geometry")
    if cfg["vocab_size"] != enc["vocab_size"] or cfg["vocab_size"] != dec["vocab_size"]:
        raise ValueError("T5Gemma 2 outer, encoder and decoder vocabularies must agree")
    if enc["hidden_size"] != dec["hidden_size"]:
        raise NotImplementedError(
            "T5Gemma 2 merged attention requires matching encoder and decoder widths"
        )
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        value = cfg[name]
        if type(value) is not int or not 0 <= value < cfg["vocab_size"]:
            raise ValueError(f"T5Gemma 2 {name} must be an integer within the vocabulary")
    from safetensors import safe_open

    fp8_scales = None
    if request.quantization == "fp8":
        from . import quantization

        with safe_open(str(directory / "model.safetensors"), framework="pt") as handle:
            quantization.reject_quantized_checkpoint(directory, cfg, handle.keys())
        layers = enc["num_hidden_layers"], dec["num_hidden_layers"]
        table = quantization.load_activation_scales(enc, dec)
        fp8_scales = quantization.gemm_input_scales(*layers, table)
    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as handle:
        weights = {
            key: handle.get_tensor(key).float().numpy()
            for key in handle.keys()
            if key.startswith(
                (
                    "model.encoder.layers.",
                    "model.encoder.embed_tokens.",
                    "model.encoder.norm.",
                    "model.decoder.",
                )
            )
        }
    # The encoder embedding is tied into both decoder lookup and the logits head.
    if weights["model.encoder.embed_tokens.weight"].shape != (
        enc["vocab_size"],
        enc["hidden_size"],
    ):
        raise ValueError("T5Gemma 2 embedding table must match the declared vocabulary and width")
    writer.set_header(family="t5gemma2", task=request.task, backend=request.backend)
    for section, config, decoder in (("encoder.plan", enc, False), ("decoder.plan", dec, True)):
        graph = Graph(weights, config, length, request.verbose, request.precision, fp8_scales)
        writer.add_bytes(section, graph.build(decoder=decoder))
    writer.add_bytes("tokenizer.json", (directory / "tokenizer.json").read_bytes())
    writer.add_json(
        "runtime.json",
        dict(
            sequence_length=length,
            hidden_size=enc["hidden_size"],
            vocab_size=cfg["vocab_size"],
            bos_id=cfg["bos_token_id"],
            eos_id=cfg["eos_token_id"],
            pad_id=cfg["pad_token_id"],
        ),
    )
