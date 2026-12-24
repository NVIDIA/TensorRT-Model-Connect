# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dia byte encoder, multichannel causal decoder and DAC TensorRT graphs."""

import json
from pathlib import Path

import ml_dtypes  # noqa: F401 -- register checkpoint NumPy dtypes
import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt

from .graph import Graph
from .codec import Graph as CodecGraph
from .quantization import make_quant_context

# Work types of the encoder and decoder engines. The DAC codec always runs in float32.
DTYPES = {"fp32": np.float32, "fp16": np.float16}
WORK = {np.dtype(np.float32): trt.float32, np.dtype(np.float16): trt.float16}


def rotary(g, x, config, heads):
    batch, length = x.shape[:2]
    dim = config["head_dim"]
    rope = config.get("rope_parameters") or dict(
        rope_theta=config.get("rope_theta", 10000), rope_type="default"
    )
    if rope["rope_type"] != "default":
        raise ValueError("dia supports default rotary embeddings")
    inv = np.float32(1) / np.float32(rope["rope_theta"]) ** (
        np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    )
    angle = np.tile(np.arange(length, dtype=np.float32)[:, None] * inv[None], (1, 2))[None, :, None]
    value = g.reshape(x, (batch, length, heads, dim))
    a = g.slice(value, (0, 0, 0, 0), (batch, length, heads, dim // 2))
    b = g.slice(value, (0, 0, 0, dim // 2), (batch, length, heads, dim // 2))
    value = g.add(
        g.mul(value, g.constant(np.cos(angle))),
        g.mul(g.cat([g.mul(b, -1), a], 3), g.constant(np.sin(angle))),
    )
    return g.reshape(value, (batch, length, heads * dim))


def self_attention(g, x, config, prefix, mask):
    heads, kv, dim = (
        config["num_attention_heads"],
        config["num_key_value_heads"],
        config["head_dim"],
    )
    q = rotary(g, g.linear(x, prefix + ".q_proj", False), config, heads)
    k = rotary(g, g.linear(x, prefix + ".k_proj", False), config, kv)
    v = g.linear(x, prefix + ".v_proj", False)
    return g.linear(
        g.attention(q, k, v, heads, kv, dim, mask=mask, scale=1), prefix + ".o_proj", False
    )


def mlp(g, x, config, prefix):
    value = g.linear(x, prefix + ".gate_up_proj", False)
    h = config["intermediate_size"]
    a = g.slice(value, (0, 0, 0), (value.shape[0], value.shape[1], h))
    b = g.slice(value, (0, 0, h), (value.shape[0], value.shape[1], h))
    return g.linear(g.mul(g.silu(a), b), prefix + ".down_proj", False)


def additive_mask(g, mask):
    """Cast the float32 additive text mask to the work type without overflowing to -inf."""
    if g.dtype == np.float32:
        return mask
    floor = g.constant(np.full((1, 1, 1, 1), np.finfo(g.dtype).min), np.float32)
    mask = g.n.add_elementwise(mask, floor, trt.ElementWiseOperation.MAX).get_output(0)
    return g.cast(mask, WORK[g.dtype])


def output(g, x, name):
    g.output(g.cast(x, trt.float32), name)


def encoder(g, config, text_capacity, debug):
    c = config["encoder_config"]
    p = "model.encoder"
    ids = g.n.add_input("input_ids", trt.int32, (1, text_capacity))
    mask = additive_mask(g, g.n.add_input("text_mask", trt.float32, (1, 1, 1, text_capacity)))
    x = g.n.add_gather(g.constant(g.weight(p + ".embedding.weight")), ids, 0).get_output(0)
    for i in range(c["num_hidden_layers"]):
        b = p + f".layers.{i}"
        x = g.add(
            x,
            self_attention(
                g, g.rms(x, b + ".pre_sa_norm", c["norm_eps"]), c, b + ".self_attention", mask
            ),
        )
        x = g.add(x, mlp(g, g.rms(x, b + ".post_sa_norm", c["norm_eps"]), c, b + ".mlp"))
        if debug:
            output(g, x, f"encoder_layer_{i}")
    output(g, g.rms(x, p + ".norm", c["norm_eps"]), "encoder_hidden")


def decoder(g, config, text_capacity, audio_capacity, debug):
    c = config["decoder_config"]
    p = "model.decoder"
    channels, vocab = c["num_channels"], c["vocab_size"]
    ids = g.n.add_input("audio_ids", trt.int32, (1, audio_capacity, channels))
    memory = g.cast(
        g.n.add_input(
            "encoder_hidden",
            trt.float32,
            (1, text_capacity, config["encoder_config"]["hidden_size"]),
        ),
        WORK[g.dtype],
    )
    mask = additive_mask(g, g.n.add_input("text_mask", trt.float32, (1, 1, 1, text_capacity)))
    last = g.n.add_input("last_index", trt.int32, (1,))
    offsets = g.constant((np.arange(channels) * vocab)[None, None], np.int32)
    tokens = g.n.add_elementwise(ids, offsets, trt.ElementWiseOperation.SUM).get_output(0)
    x = g.n.add_gather(g.constant(g.weight(p + ".embeddings.embed.weight")), tokens, 0).get_output(
        0
    )
    x = g.n.add_reduce(x, trt.ReduceOperation.SUM, 1 << 2, False).get_output(0)
    causal = g.constant(
        np.triu(
            np.full((1, 1, audio_capacity, audio_capacity), max(-1e30, np.finfo(g.dtype).min)), 1
        )
    )
    for i in range(c["num_hidden_layers"]):
        b = p + f".layers.{i}"
        x = g.add(
            x,
            self_attention(
                g, g.rms(x, b + ".pre_sa_norm", c["norm_eps"]), c, b + ".self_attention", causal
            ),
        )
        y = g.rms(x, b + ".pre_ca_norm", c["norm_eps"])
        a = b + ".cross_attention"
        q = g.linear(y, a + ".q_proj", False)
        k, v = [g.linear(memory, a + "." + n, False) for n in ("k_proj", "v_proj")]
        y = g.attention(
            q,
            k,
            v,
            c["cross_num_attention_heads"],
            c["cross_num_key_value_heads"],
            c["cross_head_dim"],
            mask=mask,
            scale=1,
        )
        x = g.add(x, g.linear(y, a + ".o_proj", False))
        x = g.add(x, mlp(g, g.rms(x, b + ".pre_mlp_norm", c["norm_eps"]), c, b + ".mlp"))
        if debug:
            output(g, x, f"decoder_layer_{i}")
    x = g.rms(x, p + ".norm", c["norm_eps"])
    if debug:
        output(g, x, "decoder_hidden")
    x = g.n.add_gather(x, last, 1).get_output(0)
    output(g, g.reshape(g.linear(x, "logits_dense", False), (1, channels, vocab)), "logits")


def compile_engine(
    weights,
    config,
    mode,
    text_capacity=256,
    audio_capacity=160,
    debug=False,
    verbose=False,
    precision="fp32",
    quant=None,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None and quant.has_fp8_weights:
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    g = Graph(network, weights, DTYPES[precision], quant)
    if mode == "encoder":
        encoder(g, config, text_capacity, debug)
    elif mode == "decoder":
        decoder(g, config, text_capacity, audio_capacity, debug)
    else:
        raise ValueError("dia unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"dia {mode} TensorRT build failed")
    return bytes(plan)


def compile_codec(weights, config, verbose=False, debug=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    g = CodecGraph(network, weights, config, debug)
    g.decode()
    profile = builder.create_optimization_profile()
    profile.set_shape("audio_codes", (1, 9, 1), (1, 9, 32), (1, 9, 128))
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("dia codec TensorRT build failed")
    return bytes(plan)


def load_weights(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    result = {}
    for name in sorted(set(index.values())):
        if Path(name).name != name:
            raise ValueError("dia unsafe checkpoint shard")
        values = load_file(str(root / name))
        if result.keys() & values.keys():
            raise ValueError("dia duplicate checkpoint tensors")
        result.update(values)
    if result.keys() != index.keys():
        raise ValueError("dia checkpoint index mismatch")
    return result


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("dia does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("dia does not support max_prefill_tokens")
    if (
        request.task not in {"text_to_speech", "audio_generation"}
        or request.precision not in DTYPES
        or request.backend != "trt"
    ):
        raise ValueError("dia requires fp16 or fp32 speech synthesis with backend=trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("dia supports one utterance without parallel sharding")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"dia supports quantization fp8 or none; got {request.quantization!r}"
        )
    if request.fp32_layers or request.mtp_seq_len is not None:
        raise NotImplementedError("dia does not support precision overrides or MTP")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("dia has no image or video profile")
    if request.max_sequence_length not in (None, 256):
        raise ValueError("dia requires a 256-byte text profile")
    from transformers import DiaConfig

    root = Path(request.model_dir)
    c = DiaConfig.from_pretrained(root, local_files_only=True).to_dict()
    if (
        c["model_type"] != "dia"
        or c["delay_pattern"] != [0, 8, 9, 10, 11, 12, 13, 14, 15]
        or c["decoder_config"]["num_channels"] != 9
        or c["decoder_config"]["vocab_size"] != 1028
    ):
        raise ValueError("dia unsupported multichannel geometry")
    if c["encoder_config"]["hidden_size"] != 1024 or c["decoder_config"]["hidden_size"] != 2048:
        raise ValueError("dia unsupported encoder or decoder width")
    decoder = c["decoder_config"]
    if tuple(decoder.get(f"{token}_token_id") for token in ("bos", "eos", "pad")) != (
        1026,
        1024,
        1025,
    ):
        raise ValueError("dia requires the published audio BOS, EOS and PAD IDs")
    for name in ("encoder_config", "decoder_config"):
        if c[name]["hidden_act"] != "silu" or c[name]["rope_parameters"]["rope_type"] != "default":
            raise ValueError("dia unsupported activation or rotary topology")
    component = json.loads((root / "audio_tokenizer_config.json").read_text())
    if component != dict(
        audio_tokenizer_class="DacModel", audio_tokenizer_name_or_path="descript/dac_44khz"
    ):
        raise ValueError("dia requires the published DAC component")
    codec_root = root / "audio_tokenizer"
    codec = json.loads((codec_root / "config.json").read_text())
    if (
        codec["model_type"] != "dac"
        or codec["sampling_rate"] != 44100
        or codec["n_codebooks"] != 9
        or codec["codebook_size"] != 1024
        or codec["codebook_dim"] != 8
        or codec["downsampling_ratios"] != [2, 4, 8, 8]
        or codec["upsampling_ratios"] != [8, 8, 4, 2]
    ):
        raise ValueError("dia unsupported DAC decoder topology")
    tokenizer = json.loads((root / "tokenizer_config.json").read_text())
    if tokenizer["tokenizer_class"] != "DiaTokenizer" or tokenizer.get("offset", 0) != 0:
        raise ValueError("dia requires its byte tokenizer")
    writer.set_header(family="dia", task=request.task, backend=request.backend)
    weights = load_weights(root)
    # fp8: the projections are quantized from the original checkpoint while the graph is built
    quant = make_quant_context(weights, c, "fp8") if request.quantization == "fp8" else None
    for mode in ("encoder", "decoder"):
        writer.add_bytes(
            mode + ".plan",
            compile_engine(
                weights, c, mode, verbose=request.verbose, precision=request.precision, quant=quant
            ),
        )
    writer.add_bytes(
        "codec.plan",
        compile_codec(load_file(str(codec_root / "model.safetensors")), codec, request.verbose),
    )
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            text_capacity=256,
            audio_capacity=160,
            channels=9,
            vocab_size=1028,
            encoder_hidden_size=c["encoder_config"]["hidden_size"],
            delay_pattern=c["delay_pattern"],
            sample_rate=44100,
            hop_length=512,
            max_new_tokens=128,
            bos_token_id=c["decoder_config"]["bos_token_id"],
            eos_token_id=c["decoder_config"]["eos_token_id"],
            pad_token_id=c["decoder_config"]["pad_token_id"],
        ),
    )
