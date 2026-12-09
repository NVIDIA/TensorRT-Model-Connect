# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep true clip lengths: group-normalized checkpoints change under padding."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes  # noqa: F401
import numpy as np
import tensorrt as trt

from . import config as config_module, graph as g
from .quantization import calibrate_wav2vec2, configure_quantized_build

_SUPPORTED_TASKS = ("speech_transcription",)
_PREFIX = "wav2vec2."


def _open_safetensors(model_dir: Path):
    from safetensors import safe_open

    path = Path(model_dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"Required safetensors checkpoint is missing: {path}")
    return safe_open(str(path), framework="numpy")


def _load(model_dir: Path):
    with _open_safetensors(model_dir) as handle:
        weights = {name: handle.get_tensor(name).astype(np.float32) for name in handle.keys()}
    shapes = {name: tuple(value.shape) for name, value in weights.items()}
    return weights, shapes


def _require_weights(weights: dict, cfg: dict) -> None:
    needed = ["lm_head.weight", "lm_head.bias",
              _PREFIX + "feature_projection.projection.weight",
              _PREFIX + "encoder.pos_conv_embed.conv.weight_g",
              _PREFIX + "encoder.pos_conv_embed.conv.weight_v",
              _PREFIX + "encoder.layer_norm.weight"]
    for index in range(len(cfg["conv_kernel"])):
        base = f"{_PREFIX}feature_extractor.conv_layers.{index}."
        needed.append(base + "conv.weight")
        if cfg["conv_bias"]:
            needed.append(base + "conv.bias")
        if index == 0 or cfg["feat_extract_norm"] == "layer":
            needed.extend((base + "layer_norm.weight", base + "layer_norm.bias"))
    for index in range(cfg["num_hidden_layers"]):
        needed.append(f"{_PREFIX}encoder.layers.{index}.attention.q_proj.weight")
        needed.append(f"{_PREFIX}encoder.layers.{index}.final_layer_norm.weight")
    missing = [name for name in needed if name not in weights]
    if missing:
        raise KeyError("wav2vec2 checkpoint is missing: " + ", ".join(sorted(missing)))


def _feature_encoder(network, audio, weights, cfg):
    hidden = audio
    for index, (kernel, stride) in enumerate(zip(cfg["conv_kernel"], cfg["conv_stride"])):
        base = f"{_PREFIX}feature_extractor.conv_layers.{index}."
        hidden = g.add_conv1d(network, hidden, weights[base + "conv.weight"], stride=stride,
                              bias=weights[base + "conv.bias"] if cfg["conv_bias"] else None)
        if cfg["feat_extract_norm"] == "layer" or index == 0:
            axis = 1 if cfg["feat_extract_norm"] == "layer" else 3
            hidden = g.add_norm(network, hidden, weights[base + "layer_norm.weight"],
                                weights[base + "layer_norm.bias"], 1e-5, axis,
                                param_axis=1)
        hidden = g.add_gelu(network, hidden)
    return hidden


def _positional(network, rows, weights, cfg):
    """Add the weight-normed grouped convolution over the time axis."""
    hidden_size = cfg["hidden_size"]
    channels = network.add_shuffle(rows)
    channels.first_transpose = (1, 0)
    channels.reshape_dims = (1, hidden_size, 1, -1)
    source = channels.get_output(0)

    base = _PREFIX + "encoder.pos_conv_embed.conv."
    kernel = g.weight_normed_kernel(weights[base + "weight_g"], weights[base + "weight_v"])
    conv = g.add_conv1d(network, source, kernel, padding=cfg["pos_kernel"] // 2,
                        groups=cfg["pos_groups"], bias=weights[base + "bias"])
    # The even kernel leaves one column more than it was given. The reference
    # drops the last one; dropping the first instead shifts every position by a
    # frame and still produces a near-correct transcript, so the side matters.
    trim = network.add_slice(conv, (0, 0, 0, 0), (1, hidden_size, 1, 1), (1, 1, 1, 1))
    trim.set_input(2, network.add_shape(source).get_output(0))
    activated = g.add_gelu(network, trim.get_output(0))

    flat = network.add_shuffle(activated)
    flat.first_transpose = (0, 3, 1, 2)
    flat.reshape_dims = (-1, hidden_size)
    return g.add_sum(network, rows, flat.get_output(0))


def _encoder_layers(network, hidden, weights, cfg, quant_ctx=None):
    heads = cfg["num_attention_heads"]
    head_dim = cfg["hidden_size"] // heads

    def linear(inp, index, stem, suffix):
        base = f"{_PREFIX}encoder.layers.{index}.{suffix}"
        if quant_ctx is None:
            return g.add_linear(network, inp, weights[base + ".weight"], weights[base + ".bias"])
        return quant_ctx.linear(
            network, inp, f"layer.{index}.{stem}", weights[base + ".weight"], weights[base + ".bias"]
        )
    for index in range(cfg["num_hidden_layers"]):
        base = f"{_PREFIX}encoder.layers.{index}."
        attention_input = hidden
        if cfg["do_stable_layer_norm"]:
            attention_input = g.add_norm(network, hidden, weights[base + "layer_norm.weight"],
                                         weights[base + "layer_norm.bias"], cfg["eps"], 1)
        query = linear(attention_input, index, "q", "attention.q_proj")
        key = linear(attention_input, index, "k", "attention.k_proj")
        value = linear(attention_input, index, "v", "attention.v_proj")
        attended = g.add_attention(network, query, key, value,
                                   num_heads=heads, head_dim=head_dim)
        attended = linear(attended, index, "o", "attention.out_proj")
        hidden = g.add_sum(network, hidden, attended)
        if not cfg["do_stable_layer_norm"]:
            hidden = g.add_norm(network, hidden, weights[base + "layer_norm.weight"],
                                weights[base + "layer_norm.bias"], cfg["eps"], 1)
        residual = hidden
        if cfg["do_stable_layer_norm"]:
            hidden = g.add_norm(network, hidden, weights[base + "final_layer_norm.weight"],
                                weights[base + "final_layer_norm.bias"], cfg["eps"], 1)
        inner = linear(hidden, index, "fc1", "feed_forward.intermediate_dense")
        inner = g.add_gelu(network, inner)
        inner = linear(inner, index, "fc2", "feed_forward.output_dense")
        hidden = g.add_sum(network, residual, inner)
        if not cfg["do_stable_layer_norm"]:
            hidden = g.add_norm(network, hidden, weights[base + "final_layer_norm.weight"],
                                weights[base + "final_layer_norm.bias"], cfg["eps"], 1)
    return hidden


def _encoder(network, projected, weights, cfg, quant_ctx=None):
    hidden = _positional(network, projected, weights, cfg)
    if not cfg["do_stable_layer_norm"]:
        hidden = g.add_norm(network, hidden, weights[_PREFIX + "encoder.layer_norm.weight"],
                            weights[_PREFIX + "encoder.layer_norm.bias"], cfg["eps"], 1)
    hidden = _encoder_layers(network, hidden, weights, cfg, quant_ctx)
    if cfg["do_stable_layer_norm"]:
        hidden = g.add_norm(network, hidden, weights[_PREFIX + "encoder.layer_norm.weight"],
                            weights[_PREFIX + "encoder.layer_norm.bias"], cfg["eps"], 1)
    return hidden


_PRECISIONS = ("fp32", "fp16")


def _builder(verbose, *, strongly_typed=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # The fp16 graph states every tensor type itself (fp16 compute, fp32 norms), and
    # Q/DQ layers need a strongly typed network; the fp32 graph keeps the default flags.
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if strongly_typed else 0
    network = builder.create_network(flags)
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    # TF32 would cap the convolutions near 1e-3 and hide a real graph error.
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    return builder, network, config


def build_engine(weights, cfg, *, max_samples, precision="fp32", quant_ctx=None,
                 verbose=False) -> bytes:
    """Build the CTC engine. ``precision`` is the compute type of the convolutions,
    projections and attention; the input waveform and the output logits stay fp32."""
    if precision not in _PRECISIONS:
        raise NotImplementedError(f"wav2vec2 builds {' or '.join(_PRECISIONS)}, not {precision}")
    half = precision == "fp16"
    builder, network, config = _builder(verbose, strongly_typed=half or quant_ctx is not None)
    configure_quantized_build(config, quant_ctx)
    audio = network.add_input("audio", trt.float32, (1, 1, 1, -1))
    if half:
        audio = network.add_cast(audio, trt.float16).get_output(0)

    hidden = _feature_encoder(network, audio, weights, cfg)
    rows = network.add_shuffle(hidden)
    rows.first_transpose = (0, 3, 1, 2)
    rows.reshape_dims = (-1, cfg["conv_dim"][-1])
    projected = g.add_norm(network, rows.get_output(0),
                           weights[_PREFIX + "feature_projection.layer_norm.weight"],
                           weights[_PREFIX + "feature_projection.layer_norm.bias"],
                           cfg["eps"], 1)
    projected = g.add_linear(network, projected,
                             weights[_PREFIX + "feature_projection.projection.weight"],
                             weights[_PREFIX + "feature_projection.projection.bias"])

    hidden = _encoder(network, projected, weights, cfg, quant_ctx)

    logits = g.add_linear(network, hidden, weights["lm_head.weight"], weights["lm_head.bias"])
    if half:
        logits = network.add_cast(logits, trt.float32).get_output(0)
    logits.name = "logits"
    network.mark_output(logits)

    profile = builder.create_optimization_profile()
    profile.set_shape("audio", (1, 1, 1, config_module.MIN_SAMPLES),
                      (1, 1, 1, min(config_module.OPT_SAMPLES, max_samples)),
                      (1, 1, 1, max_samples))
    config.add_optimization_profile(profile)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("wav2vec2 engine build failed")
    return bytes(plan)


def _refuse_quantized_checkpoint(model_dir: Path) -> None:
    """FP8 self-quantization reads original weights; a quantized checkpoint is refused."""
    if (model_dir / "hf_quant_config.json").is_file():
        raise ValueError(f"{model_dir} is already quantized (hf_quant_config.json); "
                         "fp8 self-quantization needs the original checkpoint")
    config_path = model_dir / "config.json"
    if config_path.is_file() and "quantization_config" in json.loads(
            config_path.read_text(encoding="utf-8")):
        raise ValueError(f"{model_dir} is already quantized (quantization_config); "
                         "fp8 self-quantization needs the original checkpoint")


def build(request, writer) -> None:
    """Build one wav2vec2 bundle."""
    if request.task not in _SUPPORTED_TASKS:
        raise ValueError("wav2vec2 supports only task=" + ", ".join(_SUPPORTED_TASKS))
    if request.backend not in {"trt", "trt_rtx"}:
        raise ValueError("wav2vec2 supports only backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("wav2vec2 does not support dynamic_kv_cache")
    if request.max_batch_size != 1:
        raise NotImplementedError("wav2vec2 does not support max_batch_size")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("wav2vec2 does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("wav2vec2 does not support context parallelism")
    if request.video_num_frames is not None:
        raise NotImplementedError("wav2vec2 does not support video_num_frames")
    if request.image_height is not None or request.image_width is not None:
        # The encoder reads a waveform, so there is no image to size.
        raise NotImplementedError("wav2vec2 takes audio, not an image size")
    quantization = None if request.quantization in {None, "none"} else str(request.quantization)
    if request.fp32_layers:
        raise NotImplementedError("wav2vec2 does not support mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("wav2vec2 does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("wav2vec2 does not support max_prefill_tokens")

    precision = str(request.precision).lower()
    if precision not in _PRECISIONS:
        # fp32 stays the default. fp16 is accepted when asked for: it keeps the
        # norms in fp32 and its transcripts differ from the fp32 reference on
        # a small share of clips (see the README).
        raise NotImplementedError(
            f"wav2vec2 builds {' or '.join(_PRECISIONS)}, not {precision}")

    if quantization is not None and precision != "fp16":
        # FP8 is measured and tested on the fp16 graph only (see the README).
        raise NotImplementedError(
            f"wav2vec2 quantization={quantization} builds on the fp16 graph; "
            f"use precision=fp16, not {precision}")

    model_dir = Path(request.model_dir)
    if quantization is not None:
        _refuse_quantized_checkpoint(model_dir)
    weights, shapes = _load(model_dir)
    cfg = config_module.resolve(model_dir, shapes)
    _require_weights(weights, cfg)
    quant_ctx = calibrate_wav2vec2(weights, cfg, g, quantization) if quantization else None

    # max_sequence_length is a sample count here, not a token count: it is the
    # longest clip the engine's profile will accept in one pass.
    max_samples = config_module.MAX_SAMPLES
    if request.max_sequence_length is not None:
        max_samples = int(request.max_sequence_length)
        if max_samples < config_module.MIN_SAMPLES:
            raise ValueError(
                f"wav2vec2 needs at least {config_module.MIN_SAMPLES} samples, not {max_samples}")

    writer.set_header(family="wav2vec2", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(
        weights, cfg, max_samples=max_samples, precision=precision, quant_ctx=quant_ctx,
        verbose=bool(request.verbose)))
    writer.add_json(
        "runtime.json",
        {
            "sample_rate": cfg["sample_rate"],
            "do_normalize": cfg["do_normalize"],
            "conv_kernel": cfg["conv_kernel"],
            "conv_stride": cfg["conv_stride"],
            "tokens": cfg["tokens"],
            "blank_token_id": cfg["blank_token_id"],
            "word_delimiter_token": cfg["word_delimiter_token"],
            "min_samples": config_module.MIN_SAMPLES,
            "max_samples": max_samples,
        },
    )
