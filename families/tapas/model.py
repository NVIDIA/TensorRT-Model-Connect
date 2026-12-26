# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the TAPAS encoder and its three WTQ inference heads."""

import math
from pathlib import Path
from typing import TYPE_CHECKING

from .config import TYPE_VOCAB_SIZES, TapasConfig, read_config
from .quantization import FORMATS, quantize_tapas, reject_quantized_checkpoint
from .tokenizer_data import SPECIAL_TOKENS, unicode_normalizer

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def _open_torch_checkpoint(model_dir: Path):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("TAPAS requires torch to read pytorch_model.bin") from error

    tensors = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if type(tensors) is not dict:
        from collections import OrderedDict

        if type(tensors) is not OrderedDict:
            raise ValueError("TAPAS checkpoint must contain a PyTorch state dict")
    return tensors


PRECISIONS = ("fp16", "fp32")


class _Encoder:
    """The TAPAS graph.

    In fp16 the projections, attention and GELU of the encoder run in fp16; the embedding
    sum, every layer norm (statistics and affine term) and the three heads stay fp32, and
    the engine inputs and outputs keep their fp32 types in both precisions.
    """

    def __init__(
        self,
        trt,
        network,
        config: TapasConfig,
        weights,
        length: int,
        precision="fp32",
        quant_ctx=None,
    ):
        import numpy as np

        self.trt = trt
        self.network = network
        self.config = config
        self.weights = weights
        self.length = length
        self.np = np
        self.work = np.float16 if precision == "fp16" else np.float32
        self.work_trt = trt.float16 if precision == "fp16" else trt.float32
        self.quant_ctx = quant_ctx
        # TensorRT reads the weight storage through serialization.
        self.constants = []

    def constant(self, values, dtype=None):
        values = self.np.ascontiguousarray(values, dtype=dtype or self.np.float32)
        self.constants.append(values)
        return self.network.add_constant(values.shape, self.trt.Weights(values)).get_output(0)

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def weight(self, name, shape, output_shape=None, dtype=None):
        value = self.weights.get(name)
        if (
            value is None
            or not hasattr(value, "detach")
            or tuple(value.shape) != shape
            or str(value.dtype) != "torch.float32"
        ):
            raise ValueError(f"TAPAS {name} must be float32 with shape {shape}")
        array = value.detach().numpy()
        if not self.np.isfinite(array).all():
            raise ValueError(f"TAPAS {name} contains a non-finite weight")
        return self.constant(array.reshape(output_shape or shape), dtype)

    def elt(self, op, left, right):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left, right):
        return self.elt(self.trt.ElementWiseOperation.SUM, left, right)

    def multiply(self, left, right):
        return self.elt(self.trt.ElementWiseOperation.PROD, left, right)

    def shape(self, tensor, dims, *, before=None, after=None):
        layer = self.network.add_shuffle(tensor)
        if before is not None:
            layer.first_transpose = self.trt.Permutation(before)
        layer.reshape_dims = dims
        if after is not None:
            layer.second_transpose = self.trt.Permutation(after)
        return layer.get_output(0)

    def matmul(self, left, right, *, transpose=False):
        op = self.trt.MatrixOperation
        return self.network.add_matrix_multiply(
            left, op.NONE, right, op.TRANSPOSE if transpose else op.NONE
        ).get_output(0)

    def linear(self, x, prefix, width_in, width_out):
        """``x @ W^T + b`` in the type of ``x``; an FP8 projection of ``quant_ctx`` if listed."""
        dtype = self.np.float16 if x.dtype == self.trt.float16 else self.np.float32
        bias = self.weight(prefix + ".bias", (width_out,), (1, width_out), dtype)
        if self.quant_ctx is not None and self.quant_ctx.should_quantize(prefix):
            return self.add(self.quant_ctx.linear(self.trt, self.network, x, prefix), bias)
        weight = self.weight(prefix + ".weight", (width_out, width_in), dtype=dtype)
        return self.add(self.matmul(x, weight, transpose=True), bias)

    def norm(self, x, prefix):
        """Layer norm with fp32 statistics; the result keeps the type of ``x``."""
        width = self.config.hidden_size
        gamma = self.weight(prefix + ".weight", (width,), (1, width))
        beta = self.weight(prefix + ".bias", (width,), (1, width))
        layer = self.network.add_normalization_v2(
            self.cast(x, self.trt.float32), gamma, beta, 1 << 1
        )
        layer.epsilon = self.config.layer_norm_eps
        return self.cast(layer.get_output(0), x.dtype)

    def lookup(self, field, weight_name, size):
        tensor = self.network.add_input(field, self.trt.int32, (self.length,))
        weights = self.weight(weight_name, (size, self.config.hidden_size))
        return self.network.add_gather(weights, tensor, 0).get_output(0)

    def embeddings(self):
        prefix = "tapas.embeddings."
        words = self.lookup("input_ids", prefix + "word_embeddings.weight", self.config.vocab_size)
        pos = self.lookup(
            "position_ids",
            prefix + "position_embeddings.weight",
            self.config.max_position_embeddings,
        )
        embedded = self.add(words, pos)
        for index, size in enumerate(TYPE_VOCAB_SIZES):
            table = self.lookup(
                f"type_{index}", f"{prefix}token_type_embeddings_{index}.weight", size
            )
            embedded = self.add(embedded, table)
        return self.norm(embedded, prefix + "LayerNorm")

    def attention(self, x, prefix, mask):
        width = self.config.hidden_size
        heads = self.config.num_attention_heads
        depth = width // heads

        def project(name):
            value = self.linear(x, f"{prefix}.self.{name}", width, width)
            return self.shape(value, (self.length, heads, depth), after=[1, 0, 2])

        q, k, v = (project(name) for name in ("query", "key", "value"))
        scores = self.matmul(q, k, transpose=True)
        scores = self.multiply(scores, self.constant([[[1.0 / math.sqrt(depth)]]], self.work))
        softmax = self.network.add_softmax(self.add(scores, mask))
        softmax.axes = 1 << 2
        values = self.matmul(softmax.get_output(0), v)
        values = self.shape(values, (self.length, width), before=[1, 0, 2])
        output = self.linear(values, prefix + ".output.dense", width, width)
        return self.norm(self.add(x, output), prefix + ".output.LayerNorm")

    def encoder_layer(self, x, prefix, mask):
        x = self.attention(x, prefix + ".attention", mask)
        width = self.config.hidden_size
        intermediate = self.config.intermediate_size
        hidden = self.linear(x, prefix + ".intermediate.dense", width, intermediate)
        half = self.constant([[0.5]], self.work)
        erf_arg = self.multiply(hidden, self.constant([[1.0 / math.sqrt(2.0)]], self.work))
        erf = self.network.add_unary(erf_arg, self.trt.UnaryOperation.ERF).get_output(0)
        gelu = self.multiply(
            self.multiply(hidden, half), self.add(erf, self.constant([[1.0]], self.work))
        )
        output = self.linear(gelu, prefix + ".output.dense", intermediate, width)
        return self.norm(self.add(x, output), prefix + ".output.LayerNorm")

    def score(self, x, prefix):
        width = self.config.hidden_size
        weight = self.weight(prefix + "output_weights", (width,), (width, 1))
        bias = self.weight(prefix + "output_bias", (), (1, 1))
        return self.add(self.matmul(x, weight), bias)

    def add_graph(self):
        hidden = self.cast(self.embeddings(), self.work_trt)
        mask = self.network.add_input("attention_bias", self.trt.float32, (1, 1, self.length))
        # In fp16 the -1e9 padding bias becomes -inf, which the softmax maps to zero.
        mask = self.cast(mask, self.work_trt)
        for index in range(self.config.num_hidden_layers):
            hidden = self.encoder_layer(hidden, f"tapas.encoder.layer.{index}", mask)
        hidden = self.cast(hidden, self.trt.float32)

        cell_logits = self.score(hidden, "")
        cell_logits = self.elt(
            self.trt.ElementWiseOperation.DIV,
            cell_logits,
            self.constant([[self.config.temperature]]),
        )
        column_logits = self.score(hidden, "column_")
        width = self.config.hidden_size
        cls = self.network.add_slice(hidden, (0, 0), (1, width), (1, 1)).get_output(0)
        pooled = self.linear(cls, "tapas.pooler.dense", width, width)
        pooled = self.network.add_activation(pooled, self.trt.ActivationType.TANH).get_output(0)
        aggregation = self.linear(pooled, "aggregation_classifier", width, 4)
        for name, value, length in (
            ("cell_scores", cell_logits, self.length),
            ("column_scores", column_logits, self.length),
            ("aggregation_scores", aggregation, 4),
        ):
            value = self.shape(value, (length,))
            value.name = name
            self.network.mark_output(value)


def _build_engine(
    config: TapasConfig,
    weights,
    length: int,
    verbose: bool,
    precision: str = "fp32",
    quant_ctx=None,
) -> bytes:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    # FP8 GEMMs gain from the deeper tactic search; the unquantized plan does not.
    options.builder_optimization_level = 1 if quant_ctx is None else 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        quant_ctx.configure_build(trt, options)
    encoder = _Encoder(trt, network, config, weights, length, precision, quant_ctx)
    encoder.add_graph()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("TAPAS TensorRT engine build failed")
    return bytes(plan)


def _tokenizer_json(model_dir: Path, vocab_size: int) -> bytes:
    from tokenizers import AddedToken, Tokenizer, models, normalizers, pre_tokenizers

    words = (model_dir / "vocab.txt").read_text(encoding="utf-8").splitlines()
    vocab = {word: index for index, word in enumerate(words)}
    if len(words) != vocab_size or len(vocab) != vocab_size or "" in vocab:
        raise ValueError("TAPAS vocabulary is inconsistent with the checkpoint config")
    for token in SPECIAL_TOKENS:
        if token not in vocab:
            raise ValueError(f"TAPAS vocabulary lacks {token}")
    if vocab["[PAD]"] != 0:
        raise ValueError("TAPAS padding token ID must be zero")
    tokenizer = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.add_special_tokens([AddedToken(token, normalized=False) for token in SPECIAL_TOKENS])
    return tokenizer.to_str().encode()


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("tapas does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("tapas does not support max_prefill_tokens")
    if request.task != "context_question_answering" or request.precision not in PRECISIONS:
        raise ValueError("TAPAS requires context_question_answering with fp16 or fp32 precision")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise ValueError(f"TAPAS quantization must be one of {('none', *FORMATS)}")
    if quantization is not None and request.precision != "fp16":
        raise ValueError("TAPAS FP8 requires precision fp16")
    if request.backend != "trt" or (
        request.max_batch_size,
        request.tensor_parallel_size,
        request.context_parallel_size,
    ) != (1, 1, 1):
        raise ValueError("TAPAS requires TensorRT and one request on one device")
    if request.fp32_layers or any(
        x is not None
        for x in (
            request.mtp_seq_len,
            request.image_height,
            request.image_width,
            request.video_num_frames,
        )
    ):
        raise ValueError("TAPAS received unsupported build options")
    model_dir = Path(request.model_dir)
    config = read_config(model_dir / "config.json")
    if quantization is not None:
        reject_quantized_checkpoint(model_dir)
    length = request.max_sequence_length
    if length is None:
        length = min(config.max_position_embeddings, 512)
    if type(length) is not int or not 4 <= length <= config.max_position_embeddings:
        raise ValueError("TAPAS max_sequence_length is outside the checkpoint capacity")
    tokenizer = _tokenizer_json(model_dir, config.vocab_size)
    weights = _open_torch_checkpoint(model_dir)
    quant_ctx = None
    if quantization is not None:
        quant_ctx = quantize_tapas(config, weights, quantization, precision=request.precision)
    plan = _build_engine(config, weights, length, request.verbose, request.precision, quant_ctx)
    writer.set_header(family="tapas", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json("unicode.json", unicode_normalizer())
    writer.add_json(
        "runtime.json",
        {
            "sequence_length": length,
            "num_rows": config.max_num_rows,
            "num_columns": config.max_num_columns,
            "vocab_size": config.vocab_size,
        },
    )
