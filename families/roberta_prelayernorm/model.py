# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pre-norm RoBERTa masked-token logits, including the final encoder norm."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import tensorrt as trt


def load_weights(directory: Path) -> dict:
    safe = directory / "model.safetensors"
    if safe.is_file():
        from safetensors.numpy import load_file

        return load_file(str(safe))
    import torch
    from packaging.version import Version

    if Version(torch.__version__) < Version("2.10"):
        raise RuntimeError("roberta_prelayernorm .bin checkpoints require PyTorch 2.10 or newer")
    state = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ValueError("roberta_prelayernorm requires a tensor state dictionary")
    return {key: value.detach().float().numpy() for key, value in state.items()}


def validate_config(config: dict, sequence_length: int) -> None:
    if config.get("model_type") != "roberta-prelayernorm":
        raise ValueError("expected model_type=roberta-prelayernorm")
    if config.get("architectures") != ["RobertaPreLayerNormForMaskedLM"]:
        raise ValueError("expected the masked-language-model architecture")
    if config.get("is_decoder") or config.get("add_cross_attention"):
        raise NotImplementedError("roberta_prelayernorm builds a bidirectional encoder")
    if config.get("position_embedding_type", "absolute") != "absolute":
        raise NotImplementedError("roberta_prelayernorm requires absolute positions")
    if config.get("hidden_act", "gelu") != "gelu":
        raise NotImplementedError("roberta_prelayernorm requires exact GELU")
    hidden, heads = int(config["hidden_size"]), int(config["num_attention_heads"])
    if hidden <= 0 or heads <= 0 or hidden % heads:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    capacity = int(config["max_position_embeddings"]) - int(config.get("pad_token_id", 1)) - 1
    if not 2 <= sequence_length <= capacity:
        raise ValueError(f"sequence length must be in [2, {capacity}]")


def build_engine(weights: dict, cfg: dict, sequence_length: int, *, verbose=False) -> bytes:
    """Build the published computation using strongly typed FP32 operations."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    build_config = builder.create_builder_config()
    build_config.builder_optimization_level = 3
    build_config.clear_flag(trt.BuilderFlag.TF32)
    width = int(cfg["hidden_size"])
    heads = int(cfg["num_attention_heads"])
    head_width = width // heads
    eps = float(cfg.get("layer_norm_eps", 1e-5))
    root = "roberta_prelayernorm."

    def tensor(name, shape=None):
        value = np.ascontiguousarray(weights[name], dtype=np.float32)
        if shape is not None and value.shape != shape:
            raise ValueError(f"{name} has shape {value.shape}, expected {shape}")
        return value

    def constant(values):
        values = np.ascontiguousarray(values)
        return network.add_constant(values.shape, trt.Weights(values)).get_output(0)

    def add(left, right):
        return network.add_elementwise(left, right, trt.ElementWiseOperation.SUM).get_output(0)

    def reshape(value, shape, transpose=None):
        layer = network.add_shuffle(value)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(value, name):
        matrix = tensor(name + ".weight")
        result = network.add_matrix_multiply(
            value, trt.MatrixOperation.NONE, constant(matrix.T), trt.MatrixOperation.NONE
        ).get_output(0)
        return add(result, constant(tensor(name + ".bias").reshape(1, -1)))

    def norm(value, name):
        gamma = constant(tensor(name + ".weight", (width,)).reshape(1, width))
        beta = constant(tensor(name + ".bias", (width,)).reshape(1, width))
        layer = network.add_normalization(value, gamma, beta, 1 << 1)
        layer.epsilon = eps
        return layer.get_output(0)

    def gelu(value):
        return network.add_activation(value, trt.ActivationType.GELU_ERF).get_output(0)

    ids = network.add_input("input_ids", trt.int32, (sequence_length,))
    mask = network.add_input("attention_mask", trt.int32, (sequence_length,))
    embeddings = tensor(root + "embeddings.word_embeddings.weight", (int(cfg["vocab_size"]), width))
    hidden = network.add_gather(constant(embeddings), ids, 0).get_output(0)
    offset = int(cfg.get("pad_token_id", 1)) + 1
    positions = tensor(root + "embeddings.position_embeddings.weight")[offset:offset + sequence_length]
    hidden = add(hidden, constant(positions))
    token_types = tensor(root + "embeddings.token_type_embeddings.weight")
    hidden = add(hidden, constant(token_types[:1]))
    hidden = norm(hidden, root + "embeddings.LayerNorm")
    mask_float = network.add_cast(mask, trt.float32).get_output(0)
    dropped = network.add_elementwise(
        constant(np.ones((sequence_length,), np.float32)), mask_float,
        trt.ElementWiseOperation.SUB,
    ).get_output(0)
    penalty = network.add_elementwise(
        dropped, constant(np.full((1,), -1e4, np.float32)), trt.ElementWiseOperation.PROD
    ).get_output(0)
    penalty = reshape(penalty, (1, 1, sequence_length))

    for index in range(int(cfg["num_hidden_layers"])):
        prefix = root + f"encoder.layer.{index}"
        normalized = norm(hidden, prefix + ".attention.LayerNorm")
        q, k, v = [reshape(linear(normalized, prefix + ".attention.self." + name),
                           (sequence_length, heads, head_width), (1, 0, 2))
                   for name in ("query", "key", "value")]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = network.add_elementwise(
            scores, constant(np.full((1, 1, 1), head_width ** -0.5, np.float32)),
            trt.ElementWiseOperation.PROD,
        ).get_output(0)
        probabilities = network.add_softmax(add(scores, penalty))
        probabilities.axes = 1 << 2
        context = network.add_matrix_multiply(
            probabilities.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        transpose = network.add_shuffle(context)
        transpose.first_transpose = (1, 0, 2)
        transpose.reshape_dims = (sequence_length, width)
        hidden = add(hidden, linear(transpose.get_output(0), prefix + ".attention.output.dense"))
        intermediate = norm(hidden, prefix + ".intermediate.LayerNorm")
        intermediate = gelu(linear(intermediate, prefix + ".intermediate.dense"))
        hidden = add(hidden, linear(intermediate, prefix + ".output.dense"))

    hidden = norm(hidden, root + "LayerNorm")
    hidden = gelu(linear(hidden, "lm_head.dense"))
    hidden = norm(hidden, "lm_head.layer_norm")
    decoder = weights.get("lm_head.decoder.weight")
    if decoder is None:
        if not cfg.get("tie_word_embeddings", True):
            raise ValueError("untied checkpoint has no language-model decoder weight")
        decoder = embeddings
    decoder = np.asarray(decoder, dtype=np.float32)
    if decoder.shape != embeddings.shape:
        raise ValueError("language-model decoder disagrees with vocabulary geometry")
    logits = network.add_matrix_multiply(
        hidden, trt.MatrixOperation.NONE, constant(decoder.T), trt.MatrixOperation.NONE
    ).get_output(0)
    bias_name = "lm_head.bias" if "lm_head.bias" in weights else "lm_head.decoder.bias"
    logits = add(logits, constant(tensor(bias_name, (int(cfg["vocab_size"]),)).reshape(1, -1)))
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, build_config)
    if plan is None:
        raise RuntimeError("roberta_prelayernorm engine build failed")
    return bytes(plan)


def checkpoint_vocabulary_id(directory: Path, config: dict) -> str:
    value = config.get("vocabulary_id")
    if value is not None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("roberta_prelayernorm vocabulary_id must be a non-empty string")
        return value
    snapshot = directory.resolve()
    repository = snapshot.parent.parent.name
    if snapshot.parent.name != "snapshots" or re.fullmatch(r"[0-9a-f]{40}", snapshot.name) is None:
        raise ValueError("roberta_prelayernorm needs a pinned Hub snapshot or config.json vocabulary_id")
    namespace = re.fullmatch(r"models--([A-Za-z0-9_.-]+)--([A-Za-z0-9_.-]+)", repository)
    if namespace is None:
        raise ValueError("roberta_prelayernorm needs a pinned Hub snapshot or config.json vocabulary_id")
    return f"{namespace[1]}/{namespace[2]}@{snapshot.name}"

def build(request, writer) -> None:
    if request.task != "masked_text_to_token_scores":
        raise ValueError("roberta_prelayernorm implements masked_text_to_token_scores")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("roberta_prelayernorm builds backend=trt, precision=fp32")
    if request.max_batch_size != 1 or request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise NotImplementedError("roberta_prelayernorm builds one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("roberta_prelayernorm does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("roberta_prelayernorm does not support max_prefill_tokens")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("roberta_prelayernorm builds an unquantized encoder")
    if any(value is not None for value in (request.image_height, request.image_width,
                                           request.video_num_frames, request.mtp_seq_len)):
        raise NotImplementedError("roberta_prelayernorm takes text only")
    directory = Path(request.model_dir)
    cfg = json.loads((directory / "config.json").read_text())
    sequence_length = request.max_sequence_length or 64
    validate_config(cfg, sequence_length)
    vocabulary_id = checkpoint_vocabulary_id(directory, cfg)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    token_json = json.loads((directory / "tokenizer.json").read_text())
    token_json["model"].setdefault("type", "BPE")
    if token_json["model"]["type"] != "BPE":
        raise ValueError("roberta_prelayernorm requires its byte-level BPE tokenizer")
    writer.set_header(family="roberta_prelayernorm", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(load_weights(directory), cfg, sequence_length,
                                               verbose=bool(request.verbose)))
    writer.add_json("tokenizer.json", token_json)
    writer.add_json("runtime.json", {
        "max_sequence_length": sequence_length,
        "vocab_size": int(cfg["vocab_size"]),
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "mask_token_id": tokenizer.mask_token_id,
        "vocabulary_id": vocabulary_id,
    })
