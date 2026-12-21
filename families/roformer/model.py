# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a strongly typed TensorRT bundle for RoFormer masked language modeling."""

from __future__ import annotations

import math
from pathlib import Path

import ml_dtypes
import numpy as np

from .checkpoint import RoFormerConfigSpec, load_config, load_tokenizer_assets, load_weights
from .quantization import FORMATS, quantize_roformer, reject_quantized_checkpoint

_TASK = "masked_text_to_token_scores"
_PRECISIONS = ("fp32", "fp16", "bf16")
_MAX_PLAN_BYTES = 2 * 1024 * 1024 * 1024
_MAX_LOGITS_ELEMENTS = 67108864
_MAX_ACTIVATION_ELEMENTS = 67108864
_MAX_ATTENTION_SCORE_ELEMENTS = 134217728


def vocabulary_id_for_bytes(vocab_bytes: bytes) -> str:
    acc = 0x6C62272E07BB014262B821756295C58D
    prime = 0x0000000001000000000000000000013B
    mask = (1 << 128) - 1
    for byte in vocab_bytes:
        acc = ((acc ^ byte) * prime) & mask
    return f"roformer-spe-{len(vocab_bytes)}-{acc:032x}"


def _validate_tensor_budgets(config: RoFormerConfigSpec, length: int) -> None:
    if length * config.vocab_size > _MAX_LOGITS_ELEMENTS:
        raise ValueError(
            f"RoFormer logits tensor ({length} x {config.vocab_size}) exceeds runtime element budget"
        )
    max_width = max(config.embedding_size, config.hidden_size, config.intermediate_size)
    if length * max_width > _MAX_ACTIVATION_ELEMENTS:
        raise ValueError(
            f"RoFormer activation tensor ({length} x {max_width}) exceeds element budget"
        )
    if config.num_attention_heads * length * length > _MAX_ATTENTION_SCORE_ELEMENTS:
        raise ValueError(
            f"RoFormer attention matrix ({config.num_attention_heads} x {length} x {length}) "
            "exceeds element budget"
        )


def _work_dtypes(trt, precision: str):
    if precision == "fp32":
        return np.float32, trt.float32
    if precision == "fp16":
        return np.float16, trt.float16
    if precision == "bf16":
        return ml_dtypes.bfloat16, trt.bfloat16
    raise ValueError(f"unsupported RoFormer precision: {precision!r}")


def _is_reduced_precision_weight(name: str) -> bool:
    if not name.endswith(".weight"):
        return False
    if name in {
        "roformer.encoder.embed_positions.weight",
        "roformer.embeddings.token_type_embeddings.weight",
    }:
        return False
    if name.startswith("cls.predictions."):
        return False
    if name.endswith(".LayerNorm.weight"):
        return False
    return True


def _check_storage_finiteness(weights: dict[str, np.ndarray], precision: str) -> None:
    if precision == "fp32":
        target_dtype = np.float32
    elif precision == "fp16":
        target_dtype = np.float16
    elif precision == "bf16":
        target_dtype = ml_dtypes.bfloat16
    else:
        raise ValueError(f"unsupported RoFormer precision: {precision!r}")

    for name, values in weights.items():
        if not np.isfinite(values).all():
            raise ValueError(f"RoFormer tensor {name} contains non-finite values")
        if precision == "fp32" or not _is_reduced_precision_weight(name):
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            stored = np.asarray(values, dtype=target_dtype)
            widened = stored.astype(np.float32)
        if not np.isfinite(widened).all():
            raise ValueError(
                f"RoFormer tensor {name} overflows {precision.upper()} constant range"
            )


def _rotary_tables(embed_positions: np.ndarray, length: int, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(embed_positions[:length], dtype=np.float32)
    half = head_dim // 2
    sin = np.repeat(pos[:, :half], 2, axis=-1).reshape(1, length, head_dim)
    cos = np.repeat(pos[:, half:], 2, axis=-1).reshape(1, length, head_dim)
    return np.ascontiguousarray(cos), np.ascontiguousarray(sin)


class _RoFormerEncoderGraph:
    def __init__(
        self,
        trt,
        network,
        config: RoFormerConfigSpec,
        weights: dict[str, np.ndarray],
        length: int,
        precision: str,
        quant_ctx=None,
    ):
        self.trt = trt
        self.network = network
        self.config = config
        self.weights = weights
        self.length = length
        self.precision = precision
        self.work_np, self.work_trt = _work_dtypes(trt, precision)
        self.quant_ctx = quant_ctx
        self._kept_buffers: list[np.ndarray] = []

    def constant_fp32(self, values, shape: tuple[int, ...] | None = None):
        array = np.asarray(values, dtype=np.float32)
        if shape is not None:
            array = array.reshape(shape)
        array = np.ascontiguousarray(array)
        self._kept_buffers.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def constant_work(self, values, shape: tuple[int, ...] | None = None):
        if self.precision == "fp32":
            return self.constant_fp32(values, shape)
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.asarray(values, dtype=self.work_np)
        if not np.isfinite(array.astype(np.float32)).all():
            raise ValueError(
                f"RoFormer constant overflows {self.precision.upper()} storage range"
            )
        if shape is not None:
            array = array.reshape(shape)
        array = np.ascontiguousarray(array)
        if self.precision == "bf16":
            raw_u16 = np.ascontiguousarray(array.view(np.uint16))
            self._kept_buffers.append(raw_u16)
            weights = self.trt.Weights(self.trt.bfloat16, raw_u16.ctypes.data, raw_u16.size)
            return self.network.add_constant(array.shape, weights).get_output(0)
        self._kept_buffers.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def elementwise(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left, right):
        return self.elementwise(left, right, self.trt.ElementWiseOperation.SUM)

    def sub(self, left, right):
        return self.elementwise(left, right, self.trt.ElementWiseOperation.SUB)

    def mul(self, left, right):
        return self.elementwise(left, right, self.trt.ElementWiseOperation.PROD)

    def div(self, left, right):
        return self.elementwise(left, right, self.trt.ElementWiseOperation.DIV)

    def select(self, cond, left, right):
        return self.network.add_select(cond, left, right).get_output(0)

    def reshape(self, tensor, dims: tuple[int, ...], *, first_transpose=None, second_transpose=None):
        layer = self.network.add_shuffle(tensor)
        if first_transpose is not None:
            layer.first_transpose = first_transpose
        layer.reshape_dims = dims
        if second_transpose is not None:
            layer.second_transpose = second_transpose
        return layer.get_output(0)

    def linear_fp32_from_work_weights(self, source, name: str):
        """Store weights in work_dtype while keeping activations and sums in FP32.

        A projection that ``quant_ctx`` quantizes runs as an FP8 GEMM with a float32 output.
        """
        x_fp32 = self.cast(source, self.trt.float32)
        if self.quant_ctx is not None and self.quant_ctx.should_quantize(name):
            projected = self.quant_ctx.linear(self.trt, self.network, x_fp32, name)
            return self.add(projected, self.constant_fp32(self.weights[f"{name}.bias"], (1, -1)))
        w_const = self.constant_work(self.weights[f"{name}.weight"])
        w_fp32 = self.cast(w_const, self.trt.float32)
        projected = self.network.add_matrix_multiply(
            x_fp32,
            self.trt.MatrixOperation.NONE,
            w_fp32,
            self.trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        bias = self.constant_fp32(self.weights[f"{name}.bias"], (1, -1))
        return self.add(projected, bias)

    def linear_fp32_exact(self, source, name: str):
        x_fp32 = self.cast(source, self.trt.float32)
        w_fp32 = self.constant_fp32(self.weights[f"{name}.weight"])
        projected = self.network.add_matrix_multiply(
            x_fp32,
            self.trt.MatrixOperation.NONE,
            w_fp32,
            self.trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        bias = self.constant_fp32(self.weights[f"{name}.bias"], (1, -1))
        return self.add(projected, bias)

    def layer_norm_fp32(self, source, name: str):
        x = self.cast(source, self.trt.float32)
        half = self.constant_fp32([0.5], (1, 1))
        min_x = self.network.add_reduce(x, self.trt.ReduceOperation.MIN, 1 << 1, True).get_output(0)
        max_x = self.network.add_reduce(x, self.trt.ReduceOperation.MAX, 1 << 1, True).get_output(0)
        midpoint = self.add(self.mul(min_x, half), self.mul(max_x, half))
        shifted = self.sub(x, midpoint)
        abs_shifted = self.network.add_unary(shifted, self.trt.UnaryOperation.ABS).get_output(0)
        max_abs = self.network.add_reduce(
            abs_shifted, self.trt.ReduceOperation.MAX, 1 << 1, True
        ).get_output(0)
        one = self.constant_fp32([1.0], (1, 1))
        row_scale = self.elementwise(max_abs, one, self.trt.ElementWiseOperation.MAX)
        scaled_x = self.div(shifted, row_scale)
        mean = self.network.add_reduce(
            scaled_x, self.trt.ReduceOperation.AVG, 1 << 1, True
        ).get_output(0)
        centered = self.sub(scaled_x, mean)
        variance = self.network.add_reduce(
            self.mul(centered, centered), self.trt.ReduceOperation.AVG, 1 << 1, True
        ).get_output(0)
        eps = self.constant_fp32([self.config.layer_norm_eps], (1, 1))
        inv_scale = self.div(one, row_scale)
        scaled_eps = self.mul(eps, self.mul(inv_scale, inv_scale))
        tiny = self.constant_fp32([float(np.finfo(np.float32).tiny)], (1, 1))
        stabilized = self.elementwise(
            self.add(variance, scaled_eps), tiny, self.trt.ElementWiseOperation.MAX
        )
        denom = self.network.add_unary(stabilized, self.trt.UnaryOperation.SQRT).get_output(0)
        normed = self.div(centered, denom)
        gamma = self.constant_fp32(self.weights[f"{name}.weight"], (1, -1))
        beta = self.constant_fp32(self.weights[f"{name}.bias"], (1, -1))
        return self.add(self.mul(normed, gamma), beta)

    def gelu_fp32(self, source):
        x = self.cast(source, self.trt.float32)
        inv_sqrt2 = self.constant_fp32([1.0 / math.sqrt(2.0)], (1, 1))
        one = self.constant_fp32([1.0], (1, 1))
        half = self.constant_fp32([0.5], (1, 1))
        erf = self.network.add_unary(self.mul(x, inv_sqrt2), self.trt.UnaryOperation.ERF).get_output(0)
        return self.mul(self.mul(x, half), self.add(one, erf))

    def rotate_pairwise_fp32(self, tensor, cos_const, sin_const):
        x = self.cast(tensor, self.trt.float32)
        heads = self.config.num_attention_heads
        head_dim = self.config.head_dim
        half = head_dim // 2
        paired = self.reshape(x, (heads, self.length, half, 2))
        even = self.network.add_slice(paired, (0, 0, 0, 0), (heads, self.length, half, 1), (1, 1, 1, 1)).get_output(0)
        odd = self.network.add_slice(paired, (0, 0, 0, 1), (heads, self.length, half, 1), (1, 1, 1, 1)).get_output(0)
        neg_odd = self.network.add_unary(odd, self.trt.UnaryOperation.NEG).get_output(0)
        concat = self.network.add_concatenation([neg_odd, even])
        concat.axis = 3
        rotated = self.reshape(concat.get_output(0), (heads, self.length, head_dim))
        return self.add(self.mul(x, cos_const), self.mul(rotated, sin_const))

    def mask_padded_values(self, value_mask, value_fp32):
        zero_value = self.constant_fp32([0.0], (1, 1, 1))
        return self.select(value_mask, value_fp32, zero_value)

    def compute_value_fp32(self, hidden, root: str, heads: int, head_dim: int, cos_const, sin_const):
        proj = self.linear_fp32_from_work_weights(hidden, f"{root}.self.value")
        value = self.reshape(proj, (self.length, heads, head_dim), second_transpose=(1, 0, 2))
        if self.config.rotary_value:
            return self.rotate_pairwise_fp32(value, cos_const, sin_const)
        return self.cast(value, self.trt.float32)

    def attention(self, hidden, key_mask, value_mask, cos_const, sin_const, index: int):
        root = f"roformer.encoder.layer.{index}.attention"
        heads = self.config.num_attention_heads
        head_dim = self.config.head_dim

        def split_heads(proj_tensor):
            return self.reshape(
                proj_tensor, (self.length, heads, head_dim), second_transpose=(1, 0, 2)
            )

        query = split_heads(self.linear_fp32_from_work_weights(hidden, f"{root}.self.query"))
        key = split_heads(self.linear_fp32_from_work_weights(hidden, f"{root}.self.key"))
        query_fp32 = self.rotate_pairwise_fp32(query, cos_const, sin_const)
        key_fp32 = self.rotate_pairwise_fp32(key, cos_const, sin_const)
        value_fp32 = self.compute_value_fp32(hidden, root, heads, head_dim, cos_const, sin_const)
        masked_value = self.mask_padded_values(value_mask, value_fp32)

        scale = self.constant_fp32([1.0 / math.sqrt(head_dim)], (1, 1, 1))
        scaled_query = self.mul(query_fp32, scale)
        one_3d = self.constant_fp32([1.0], (1, 1, 1))
        q_abs = self.network.add_unary(scaled_query, self.trt.UnaryOperation.ABS).get_output(0)
        k_abs = self.network.add_unary(key_fp32, self.trt.UnaryOperation.ABS).get_output(0)
        q_scale = self.elementwise(
            self.network.add_reduce(q_abs, self.trt.ReduceOperation.MAX, (1 << 1) | (1 << 2), True).get_output(0),
            one_3d,
            self.trt.ElementWiseOperation.MAX,
        )
        k_scale = self.elementwise(
            self.network.add_reduce(k_abs, self.trt.ReduceOperation.MAX, (1 << 1) | (1 << 2), True).get_output(0),
            one_3d,
            self.trt.ElementWiseOperation.MAX,
        )
        unit_scores = self.network.add_matrix_multiply(
            self.div(scaled_query, q_scale),
            self.trt.MatrixOperation.NONE,
            self.div(key_fp32, k_scale),
            self.trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        mask_floor = self.constant_fp32([float(np.finfo(np.float32).min)], (1, 1, 1))
        masked_unit = self.select(key_mask, unit_scores, mask_floor)
        max_unit = self.network.add_reduce(
            masked_unit, self.trt.ReduceOperation.MAX, 1 << 2, True
        ).get_output(0)
        shifted_unit = self.sub(unit_scores, max_unit)
        score_neg_cap = self.constant_fp32([-1.0e38], (1, 1, 1))
        step1 = self.elementwise(
            self.mul(shifted_unit, q_scale),
            score_neg_cap,
            self.trt.ElementWiseOperation.MAX,
        )
        scores = self.elementwise(
            self.mul(step1, k_scale),
            score_neg_cap,
            self.trt.ElementWiseOperation.MAX,
        )
        masked_scores = self.select(key_mask, scores, mask_floor)
        softmax = self.network.add_softmax(masked_scores)
        softmax.axes = 1 << 2
        probs = softmax.get_output(0)

        context_heads = self.network.add_matrix_multiply(
            probs,
            self.trt.MatrixOperation.NONE,
            masked_value,
            self.trt.MatrixOperation.NONE,
        ).get_output(0)
        context = self.reshape(
            context_heads, (self.length, self.config.hidden_size), first_transpose=(1, 0, 2)
        )
        attn_proj = self.linear_fp32_from_work_weights(context, f"{root}.output.dense")
        residual = self.add(attn_proj, hidden)
        return self.layer_norm_fp32(residual, f"{root}.output.LayerNorm")

    def build_logits(self):
        ids = self.network.add_input("input_ids", self.trt.int32, (self.length,))
        mask = self.network.add_input("attention_mask", self.trt.int32, (self.length,))
        keep = self.cast(mask, self.trt.bool)
        key_mask = self.reshape(keep, (1, 1, self.length))
        value_mask = self.reshape(keep, (1, self.length, 1))

        word_table = self.constant_work(self.weights["roformer.embeddings.word_embeddings.weight"])
        gathered = self.network.add_gather(word_table, ids, 0).get_output(0)
        token_type_zero = self.constant_fp32(
            self.weights["roformer.embeddings.token_type_embeddings.weight"][0:1], (1, -1)
        )
        emb_sum = self.add(self.cast(gathered, self.trt.float32), token_type_zero)
        hidden = self.layer_norm_fp32(emb_sum, "roformer.embeddings.LayerNorm")
        if self.config.embedding_size != self.config.hidden_size:
            hidden = self.linear_fp32_from_work_weights(hidden, "roformer.embeddings_project")

        cos_arr, sin_arr = _rotary_tables(
            self.weights["roformer.encoder.embed_positions.weight"],
            self.length,
            self.config.head_dim,
        )
        cos_const = self.constant_fp32(cos_arr)
        sin_const = self.constant_fp32(sin_arr)

        for index in range(self.config.num_hidden_layers):
            hidden = self.attention(hidden, key_mask, value_mask, cos_const, sin_const, index)
            layer = f"roformer.encoder.layer.{index}"
            inter = self.gelu_fp32(
                self.linear_fp32_from_work_weights(hidden, f"{layer}.intermediate.dense")
            )
            ff_proj = self.linear_fp32_from_work_weights(inter, f"{layer}.output.dense")
            ff_residual = self.add(ff_proj, hidden)
            hidden = self.layer_norm_fp32(ff_residual, f"{layer}.output.LayerNorm")

        transformed = self.gelu_fp32(
            self.linear_fp32_exact(hidden, "cls.predictions.transform.dense")
        )
        transformed = self.layer_norm_fp32(transformed, "cls.predictions.transform.LayerNorm")
        return self.linear_fp32_exact(transformed, "cls.predictions.decoder")


def _verify_network_io_signature(trt, network, length: int, vocab_size: int) -> None:
    if network.num_inputs != 2 or network.num_outputs != 1:
        raise RuntimeError("unexpected RoFormer TensorRT network I/O count")
    expected_inputs = {
        "input_ids": (trt.int32, (length,)),
        "attention_mask": (trt.int32, (length,)),
    }
    seen_inputs = {}
    for idx in range(network.num_inputs):
        inp = network.get_input(idx)
        seen_inputs[inp.name] = (inp.dtype, tuple(inp.shape))
    if seen_inputs != expected_inputs:
        raise RuntimeError("unexpected RoFormer TensorRT network input signature")
    out = network.get_output(0)
    if out.name != "logits" or out.dtype != trt.float32 or tuple(out.shape) != (length, vocab_size):
        raise RuntimeError("unexpected RoFormer TensorRT logits output signature")


def build_engine(
    config: RoFormerConfigSpec,
    weights: dict[str, np.ndarray],
    length: int,
    precision: str,
    verbose: bool,
    quant_ctx=None,
) -> bytes:
    """Build the plan; ``quant_ctx`` (``quantization.RoFormerQuantContext``) adds FP8 projections."""
    import tensorrt as trt

    _validate_tensor_budgets(config, length)
    _check_storage_finiteness(weights, precision)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        quant_ctx.configure_build(trt, options)

    graph = _RoFormerEncoderGraph(trt, network, config, weights, length, precision, quant_ctx)
    logits = graph.build_logits()
    logits.name = "logits"
    network.mark_output(logits)
    _verify_network_io_signature(trt, network, length, config.vocab_size)

    plan = builder.build_serialized_network(network, options)
    # Re-verify after build_serialized_network in case a graph_transform mutated network I/O
    _verify_network_io_signature(trt, network, length, config.vocab_size)
    del graph
    if plan is None:
        raise RuntimeError("TensorRT failed to serialize the RoFormer engine")
    plan_bytes = bytes(plan)
    if len(plan_bytes) == 0 or len(plan_bytes) > _MAX_PLAN_BYTES:
        raise RuntimeError("serialized RoFormer TensorRT engine exceeds runtime section bounds")
    return plan_bytes


def build(request, writer) -> None:
    """Build one single-GPU, single-sequence RoFormer masked-LM bundle."""
    if request.family != "roformer":
        raise ValueError(f"RoFormer builder requires family='roformer', got {request.family!r}")
    if request.task != _TASK:
        raise ValueError(f"RoFormer supports only task {_TASK!r}, got {request.task!r}")
    if request.backend != "trt":
        raise ValueError(f"RoFormer supports only the 'trt' backend, got {request.backend!r}")
    if not isinstance(request.precision, str) or request.precision.lower() not in _PRECISIONS:
        raise ValueError(f"RoFormer precision must be one of {_PRECISIONS}, got {request.precision!r}")
    precision = request.precision.lower()
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(
            f"RoFormer quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    if quantization is not None and precision != "fp32":
        raise ValueError(f"RoFormer FP8 requires precision fp32, got {precision!r}")
    if request.fp32_layers:
        raise ValueError("RoFormer does not support per-layer fp32_layers overrides")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("RoFormer supports max_batch_size=1, tensor_parallel_size=1, context_parallel_size=1")
    if request.dynamic_kv_cache:
        raise NotImplementedError("roformer does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("roformer does not support max_prefill_tokens")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("RoFormer does not support MTP speculative decoding")
    if any(
        value is not None
        for value in (request.image_height, request.image_width, request.video_num_frames)
    ):
        raise ValueError("RoFormer does not accept image or video build dimensions")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)
    length = config.max_position_embeddings if request.max_sequence_length is None else request.max_sequence_length
    if type(length) is not int or not 2 <= length <= config.max_position_embeddings:
        raise ValueError(
            f"RoFormer max_sequence_length must be an integer in [2, {config.max_position_embeddings}]"
        )
    _validate_tensor_budgets(config, length)

    if quantization is not None:
        reject_quantized_checkpoint(model_dir)
    tokenizer = load_tokenizer_assets(model_dir, config)
    weights = load_weights(model_dir, config)
    quant_ctx = None
    if quantization is not None:
        quant_ctx = quantize_roformer(config, weights, quantization, precision=precision)
    plan = build_engine(config, weights, length, precision, bool(request.verbose), quant_ctx)

    writer.set_header(family="roformer", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_bytes("vocab.txt", tokenizer.vocab_bytes)
    writer.add_bytes("splits.txt", tokenizer.splits_bytes)
    writer.add_json(
        "runtime.json",
        {
            "sequence_length": length,
            "vocab_size": config.vocab_size,
            "pad_token_id": tokenizer.pad_token_id,
            "unk_token_id": tokenizer.unk_token_id,
            "cls_token_id": tokenizer.cls_token_id,
            "sep_token_id": tokenizer.sep_token_id,
            "mask_token_id": tokenizer.mask_token_id,
            "vocabulary_id": vocabulary_id_for_bytes(tokenizer.vocab_bytes),
        },
    )
