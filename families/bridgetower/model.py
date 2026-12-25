# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a BridgeTower bundle (vision, text, and cross-modal TensorRT engines)."""

from __future__ import annotations

from pathlib import Path

from .config import BridgeTowerConfig, resolve_config
from .tokenizer_contract import validate_tokenizer_json
from .weights import load_weights

_SUPPORTED_TASKS = (
    "image_text_to_embedding",
    "image_to_embedding",
    "text_to_embedding",
    "text_image_to_relevance",
)
_SUPPORTED_PRECISIONS = frozenset({"fp16", "fp32"})
_SUPPORTED_QUANTIZATIONS = (None, "none", "fp8")


def _require_optional_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"bridgetower {name} must be an integer, got {value!r}")
    return value


def _validate_request(request, cfg: BridgeTowerConfig) -> int:
    if request.backend != "trt":
        raise NotImplementedError(f"bridgetower supports only backend='trt', got {request.backend!r}")
    if request.task not in _SUPPORTED_TASKS:
        raise NotImplementedError(
            f"bridgetower supports {_SUPPORTED_TASKS}, got task={request.task!r}"
        )
    if request.precision not in _SUPPORTED_PRECISIONS:
        raise NotImplementedError(
            f"bridgetower supports precision 'fp16' or 'fp32', got precision={request.precision!r}"
        )
    if request.quantization not in _SUPPORTED_QUANTIZATIONS:
        raise NotImplementedError(
            f"bridgetower supports quantization 'fp8' or none, got {request.quantization!r}"
        )
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("bridgetower supports only tensor_parallel_size=1")
    if request.context_parallel_size != 1:
        raise NotImplementedError("bridgetower supports only context_parallel_size=1")
    if request.max_batch_size != 1:
        raise NotImplementedError("bridgetower supports only max_batch_size=1")
    if request.video_num_frames is not None:
        raise NotImplementedError("bridgetower does not accept video_num_frames")
    if request.fp32_layers:
        raise NotImplementedError("bridgetower does not accept fp32_layers overrides")
    if request.dynamic_kv_cache:
        raise NotImplementedError("bridgetower does not support dynamic_kv_cache")
    if request.graph_transform is not None:
        raise NotImplementedError("bridgetower does not support custom graph_transform hooks")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("bridgetower does not support mtp_seq_len")

    image_height = _require_optional_int(request.image_height, "image_height")
    image_width = _require_optional_int(request.image_width, "image_width")
    if image_height is not None and image_height != cfg.vision.image_size:
        raise NotImplementedError(
            f"bridgetower fixed position embeddings require image_height={cfg.vision.image_size}, "
            f"got {image_height}"
        )
    if image_width is not None and image_width != cfg.vision.image_size:
        raise NotImplementedError(
            f"bridgetower fixed position embeddings require image_width={cfg.vision.image_size}, "
            f"got {image_width}"
        )

    max_model_seq = cfg.text.max_model_sequence_length
    req_seq = _require_optional_int(request.max_sequence_length, "max_sequence_length")
    if req_seq is None:
        return max_model_seq
    if req_seq < 2 or req_seq > max_model_seq:
        raise ValueError(
            f"bridgetower max_sequence_length ({req_seq}) must lie in [2, {max_model_seq}]"
        )
    return req_seq


def _require_task_heads(task: str, has_itc_heads: bool, has_itm_head: bool) -> None:
    if task == "text_image_to_relevance" and not has_itm_head:
        raise ValueError("bridgetower checkpoint lacks itm_score weights for text_image_to_relevance")
    if task in {"image_text_to_embedding", "image_to_embedding", "text_to_embedding"} and not has_itc_heads:
        raise ValueError(f"bridgetower checkpoint lacks itc_* head weights for {task}")
    if not has_itc_heads and not has_itm_head:
        raise ValueError("bridgetower checkpoint contains neither itc_* nor itm_score head weights")


def build(request, writer) -> None:
    model_dir = Path(request.model_dir)
    cfg = resolve_config(model_dir)
    if request.backend != "trt":
        raise NotImplementedError(f"bridgetower supports only backend='trt', got {request.backend!r}")
    if request.task not in _SUPPORTED_TASKS:
        raise NotImplementedError(
            f"bridgetower supports {_SUPPORTED_TASKS}, got task={request.task!r}"
        )
    if request.precision not in _SUPPORTED_PRECISIONS:
        raise NotImplementedError(
            f"bridgetower supports precision 'fp16' or 'fp32', got precision={request.precision!r}"
        )
    if request.quantization not in _SUPPORTED_QUANTIZATIONS:
        raise NotImplementedError(
            f"bridgetower supports quantization 'fp8' or none, got {request.quantization!r}"
        )
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("bridgetower supports only tensor_parallel_size=1")
    if request.context_parallel_size != 1:
        raise NotImplementedError("bridgetower supports only context_parallel_size=1")
    if request.max_batch_size != 1:
        raise NotImplementedError("bridgetower supports only max_batch_size=1")
    if request.video_num_frames is not None:
        raise NotImplementedError("bridgetower does not accept video_num_frames")
    if request.fp32_layers:
        raise NotImplementedError("bridgetower does not accept fp32_layers overrides")
    if request.dynamic_kv_cache:
        raise NotImplementedError("bridgetower does not support dynamic_kv_cache")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("bridgetower does not support mtp_seq_len")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("bridgetower does not support max_prefill_tokens")
    if request.image_height is not None and (
        isinstance(request.image_height, bool)
        or not isinstance(request.image_height, int)
        or request.image_height != cfg.vision.image_size
    ):
        raise NotImplementedError(
            f"bridgetower fixed position embeddings require image_height={cfg.vision.image_size}, "
            f"got {request.image_height!r}"
        )
    if request.image_width is not None and (
        isinstance(request.image_width, bool)
        or not isinstance(request.image_width, int)
        or request.image_width != cfg.vision.image_size
    ):
        raise NotImplementedError(
            f"bridgetower fixed position embeddings require image_width={cfg.vision.image_size}, "
            f"got {request.image_width!r}"
        )
    max_seq_len = _validate_request(request, cfg)
    _ = request.max_sequence_length
    tokenizer_bytes = validate_tokenizer_json(model_dir / "tokenizer.json", cfg)
    weights = load_weights(model_dir, cfg)
    _require_task_heads(request.task, weights.has_itc_heads, weights.has_itm_head)
    quant = None
    if request.quantization == "fp8":
        from .config import load_json_no_duplicates
        from .quantization import calibrate_bridgetower

        # The projections are quantized from the original checkpoint; only the Q/DQ
        # constants of the quantized projections are new.
        quant = calibrate_bridgetower(
            weights.tensors,
            load_json_no_duplicates(model_dir / "config.json"),
            "fp8",
            precision=request.precision,
        )

    import tensorrt as trt

    from .graph import (
        build_cross_modal_network,
        build_text_network,
        build_vision_network,
        serialize_engine,
    )

    severity = trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING
    logger = trt.Logger(severity)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    opt_seq = min(32, max_seq_len)

    vision_keepalive: list = []
    vision_net = builder.create_network(flags)
    build_vision_network(vision_net, cfg, weights, request.precision, vision_keepalive, quant)
    vision_plan = serialize_engine(builder, vision_net, quant=quant)
    del vision_net, vision_keepalive

    text_keepalive: list = []
    text_net = builder.create_network(flags)
    build_text_network(text_net, cfg, weights, request.precision, text_keepalive, quant)
    text_plan = serialize_engine(
        builder,
        text_net,
        profile_shapes={
            "input_ids": ((1, 1), (1, opt_seq), (1, max_seq_len)),
            "position_ids": ((1, 1), (1, opt_seq), (1, max_seq_len)),
            "attention_mask": ((1, 1), (1, opt_seq), (1, max_seq_len)),
        },
        quant=quant,
    )
    del text_net, text_keepalive

    cm_keepalive: list = []
    cm_net = builder.create_network(flags)
    build_cross_modal_network(cm_net, cfg, weights, request.precision, cm_keepalive, quant)
    k_layers = cfg.num_hidden_layers
    d = cfg.hidden_size
    n_img = cfg.vision.num_positions
    cm_plan = serialize_engine(
        builder,
        cm_net,
        profile_shapes={
            "image_bridge": (
                (1, k_layers, n_img, d),
                (1, k_layers, n_img, d),
                (1, k_layers, n_img, d),
            ),
            "text_bridge": (
                (1, k_layers, 1, d),
                (1, k_layers, opt_seq, d),
                (1, k_layers, max_seq_len, d),
            ),
            "attention_mask": ((1, 1), (1, opt_seq), (1, max_seq_len)),
        },
        quant=quant,
    )
    del cm_net, cm_keepalive

    runtime_json = {
        "precision": request.precision,
        "hidden_size": cfg.hidden_size,
        "num_cross_layers": cfg.num_hidden_layers,
        "num_image_tokens": cfg.vision.num_positions,
        "contrastive_hidden_size": cfg.contrastive_hidden_size,
        "max_sequence_length": max_seq_len,
        "vocab_size": cfg.text.vocab_size,
        "pad_token_id": cfg.text.pad_token_id,
        "bos_token_id": cfg.text.bos_token_id,
        "eos_token_id": cfg.text.eos_token_id,
        "has_itc_heads": weights.has_itc_heads,
        "has_itm_head": weights.has_itm_head,
        "shortest_edge": cfg.preprocess.shortest_edge,
        "crop_size": cfg.preprocess.crop_size,
        "size_divisor": cfg.preprocess.size_divisor,
        "resample": cfg.preprocess.resample,
        "rescale_factor": cfg.preprocess.rescale_factor,
        "image_mean": list(cfg.preprocess.image_mean),
        "image_std": list(cfg.preprocess.image_std),
    }

    writer.set_header(family="bridgetower", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", runtime_json)
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    writer.add_bytes("vision.plan", vision_plan)
    writer.add_bytes("text.plan", text_plan)
    writer.add_bytes("cross_modal.plan", cm_plan)
