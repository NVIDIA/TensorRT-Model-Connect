# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Granite Speech Plus conformer, window Q-Former and scaled Granite decoder."""

import json
import math
from pathlib import Path
import ml_dtypes  # noqa: F401 -- BF16 NumPy checkpoint registration
import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt
from .graph import WORK_TYPES, Graph


def conv1d(g, x, p, padding=0, groups=1):
    batch, channels, frames = x.shape
    w = g.weight(p + ".weight")
    kernel = w.shape[-1]
    layer = g.n.add_convolution_nd(
        g.reshape(x, (batch, channels, frames, 1)),
        w.shape[0],
        (kernel, 1),
        g.weights(w.reshape(*w.shape, 1)),
        g.weights(g.weight(p + ".bias")) if p + ".bias" in g.w else trt.Weights(),
    )
    layer.padding_nd = (padding, 0)
    layer.num_groups = groups
    return g.reshape(layer.get_output(0), (batch, w.shape[0], frames))


def audio(g, c, frames=208, debug=False):
    ec = c["encoder_config"]
    p = "model.encoder"
    h = ec["hidden_dim"]
    context = ec["context_size"]
    nblocks = math.ceil(frames / context)
    padded = nblocks * context
    features = g.n.add_input("input_features", trt.float32, (1, frames, ec["input_dim"]))
    x = g.linear(g.cast(features, g.work), p + ".input_linear")
    exported = []
    export_layers = ec.get("cat_hidden_layers") or ()
    if 0 in export_layers:
        exported.append(x)
    if debug:
        g.output(x, "input_projection")
    for i in range(ec["num_layers"]):
        b = f"{p}.layers.{i}"

        def ff(value, name):
            z = g.norm(value, name + ".pre_norm", 1e-5)
            return g.linear(g.silu(g.linear(z, name + ".up_proj")), name + ".down_proj")

        x = g.add(x, g.mul(ff(x, b + ".ff1"), 0.5))
        a = b + ".attn"
        y = g.norm(x, a + ".pre_norm", 1e-5)
        if padded != frames:
            y = g.cat([y, g.constant(np.zeros((1, padded - frames, h), np.float32))], 1)
        heads, dim = ec["num_heads"], ec["dim_head"]
        q = g.reshape(g.linear(y, a + ".to_q", False), (nblocks, context, heads, dim), (0, 2, 1, 3))
        kv = g.linear(y, a + ".to_kv", False)
        k, v = [
            g.reshape(
                g.slice(kv, (0, 0, j * heads * dim), (1, padded, heads * dim)),
                (nblocks, context, heads, dim),
                (0, 2, 1, 3),
            )
            for j in range(2)
        ]
        distances = np.arange(context)[:, None] - np.arange(context)[None, :] + ec["max_pos_emb"]
        relative = g.weight(a + ".rel_pos_emb.weight")[distances].transpose(0, 2, 1)
        pos = g.n.add_matrix_multiply(
            g.transpose(q, (0, 2, 1, 3)),
            trt.MatrixOperation.NONE,
            g.constant(relative[None]),
            trt.MatrixOperation.NONE,
        ).get_output(0)
        pos = g.cast(g.mul(g.transpose(pos, (0, 2, 1, 3)), dim**-0.5), trt.float32)
        if padded != frames:
            mask = np.zeros((nblocks, 1, context, context), np.float32)
            remainder = frames % context
            mask[-1, :, remainder:, :] = np.finfo(np.float32).min
            mask[-1, :, :, remainder:] = np.finfo(np.float32).min
            pos = g.add(pos, g.constant(mask, None))
        score = g.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        score = g.add(g.cast(g.mul(score, dim**-0.5), trt.float32), pos)
        y = g.attend(score, v)
        y = g.reshape(g.transpose(y, (0, 2, 1, 3)), (1, padded, heads * dim))
        y = g.slice(y, (0, 0, 0), (1, frames, heads * dim))
        x = g.add(x, g.linear(y, a + ".to_out"))
        a = b + ".conv"
        y = g.transpose(g.norm(x, a + ".norm", 1e-5), (0, 2, 1))
        y = conv1d(g, y, a + ".up_conv")
        inner = ec["conv_expansion_factor"] * h
        first, second = [g.slice(y, (0, j * inner, 0), (1, inner, frames)) for j in range(2)]
        y = g.mul(first, g.activate(second, trt.ActivationType.SIGMOID))
        y = conv1d(g, y, a + ".depth_conv.conv", padding=ec["conv_kernel_size"] // 2, groups=inner)
        scale = g.weight(a + ".batch_norm.weight") / np.sqrt(
            g.weight(a + ".batch_norm.running_var") + np.float32(1e-5)
        )
        shift = g.weight(a + ".batch_norm.bias") - g.weight(a + ".batch_norm.running_mean") * scale
        y = g.add(g.mul(y, g.constant(scale[None, :, None])), g.constant(shift[None, :, None]))
        y = g.transpose(conv1d(g, g.silu(y), a + ".down_conv"), (0, 2, 1))
        x = g.add(x, y)
        x = g.norm(g.add(x, g.mul(ff(x, b + ".ff2"), 0.5)), b + ".post_norm", 1e-5)
        if debug:
            g.output(x, f"encoder_layer_{i}")
        if i + 1 == ec["num_layers"] // 2:
            logits = g.linear(x, p + ".out")
            sm = g.n.add_softmax(g.cast(logits, trt.float32))
            sm.axes = 4
            x = g.add(x, g.linear(g.cast(sm.get_output(0), g.work), p + ".out_mid"))
        if i + 1 in export_layers:
            exported.append(x)
    if exported:
        x = g.cat([*exported, x], 2)
    if debug:
        g.output(x, "encoder_features")
    p = "model.projector"
    window = c["window_size"]
    blocks = math.ceil(frames / window)
    hidden = x.shape[-1]
    if blocks * window != frames:
        x = g.cat([x, g.constant(np.zeros((1, blocks * window - frames, hidden), np.float32))], 1)
    context_values = g.reshape(x, (blocks, window, hidden))
    qc = c["projector_config"]
    queries = window // c["downsample_rate"]
    h = qc["hidden_size"]
    x = g.constant(np.broadcast_to(g.weight(p + ".query"), (blocks, queries, h)))
    x = g.norm(x, p + ".qformer.layernorm", qc["layer_norm_eps"])
    for i in range(qc["num_hidden_layers"]):
        b = f"{p}.qformer.encoder.layer.{i}"
        for name, source in [("attention", x), ("crossattention", context_values)]:
            if name == "crossattention" and i % qc["cross_attention_frequency"]:
                continue
            a = b + "." + name
            y = g.attention(
                g.linear(x, a + ".attention.query"),
                g.linear(source, a + ".attention.key"),
                g.linear(source, a + ".attention.value"),
                qc["num_attention_heads"],
                qc["num_attention_heads"],
                h // qc["num_attention_heads"],
            )
            x = g.norm(
                g.add(x, g.linear(y, a + ".output.dense")),
                a + ".output.LayerNorm",
                qc["layer_norm_eps"],
            )
        y = g.gelu(g.linear(x, b + ".intermediate_query.dense"))
        x = g.norm(
            g.add(x, g.linear(y, b + ".output_query.dense")),
            b + ".output_query.LayerNorm",
            qc["layer_norm_eps"],
        )
        if debug:
            g.output(x, f"projector_layer_{i}")
    x = g.reshape(x, (1, blocks * queries, h))
    g.output(g.linear(x, p + ".linear"), "audio_features")


def rotary_parameters(config):
    dim = config["hidden_size"] // config["num_attention_heads"]
    r = config["rope_parameters"]
    base = r["rope_theta"]
    frequencies = np.float32(base) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))
    if r["rope_type"] == "default":
        return np.float32(1) / frequencies, np.float32(1)
    if r["rope_type"] != "yarn":
        raise ValueError("granite_speech_plus unsupported rotary scaling")
    factor = r["factor"]
    original = r["original_max_position_embeddings"]

    def correction(beta):
        return dim * math.log(original / (beta * 2 * math.pi)) / (2 * math.log(base))

    low = correction(r.get("beta_fast") or 32)
    high = correction(r.get("beta_slow") or 1)
    if r.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(0, low), min(dim - 1, high)
    if high == low:
        high += 0.001
    ramp = np.clip(
        (np.arange(dim // 2, dtype=np.float32) - np.float32(low)) / np.float32(high - low), 0, 1
    )
    inv = (np.float32(1) / (np.float32(factor) * frequencies)) * ramp + (
        np.float32(1) / frequencies
    ) * (np.float32(1) - ramp)
    attention_factor = r.get("attention_factor")
    if attention_factor is None:
        log_scale = 0.1 * math.log(max(factor, 1))
        mscale, mscale_all_dim = r.get("mscale"), r.get("mscale_all_dim")
        if mscale and mscale_all_dim:
            attention_factor = (1 + log_scale * mscale) / (1 + log_scale * mscale_all_dim)
        else:
            attention_factor = 1 + log_scale
    return inv, np.float32(attention_factor)


def text(g, c, capacity=256, frames=208, debug=False):
    tc = c["text_config"]
    p = "model.language_model"
    h = tc["hidden_size"]
    heads = tc["num_attention_heads"]
    kv = tc["num_key_value_heads"]
    dim = h // heads
    count = math.ceil(frames / c["window_size"]) * (c["window_size"] // c["downsample_rate"])
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    indices = g.n.add_input("audio_indices", trt.int32, (1, capacity))
    features = g.cast(g.n.add_input("audio_features", trt.float32, (count, h)), g.work)
    last = g.n.add_input("last_index", trt.int32, (1,))
    mask = g.n.add_elementwise(
        ids, g.constant([[c["audio_token_index"]]], np.int32), trt.ElementWiseOperation.EQUAL
    ).get_output(0)
    numeric_ids = g.n.add_select(mask, g.constant([[0]], np.int32), ids).get_output(0)
    x = g.n.add_gather(g.constant(g.weight(p + ".embed_tokens.weight")), numeric_ids, 0).get_output(
        0
    )
    visual = g.n.add_gather(features, indices, 0).get_output(0)
    x = g.mul(
        g.n.add_select(g.reshape(mask, (1, capacity, 1)), visual, x).get_output(0),
        tc["embedding_multiplier"],
    )
    inv, scale = rotary_parameters(tc)
    angle = np.arange(capacity, dtype=np.float32)[:, None] * inv[None]
    angle = np.tile(angle, (1, 2))[None, :, None]
    cos = g.constant(np.cos(angle) * scale)
    sin = g.constant(np.sin(angle) * scale)
    causal = g.constant(np.triu(np.full((1, 1, capacity, capacity), -1e30, np.float32), 1), None)

    def rotate(t, nh):
        t = g.reshape(t, (1, capacity, nh, dim))
        a = g.slice(t, (0, 0, 0, 0), (1, capacity, nh, dim // 2))
        b = g.slice(t, (0, 0, 0, dim // 2), (1, capacity, nh, dim // 2))
        return g.reshape(
            g.add(g.mul(t, cos), g.mul(g.cat([g.mul(b, -1), a], 3), sin)), (1, capacity, nh * dim)
        )

    for i in range(tc["num_hidden_layers"]):
        b = f"{p}.layers.{i}"
        y = g.rms(x, b + ".input_layernorm", tc["rms_norm_eps"])
        q = rotate(g.linear(y, b + ".self_attn.q_proj", False), heads)
        k = rotate(g.linear(y, b + ".self_attn.k_proj", False), kv)
        v = g.linear(y, b + ".self_attn.v_proj", False)
        y = g.linear(
            g.attention(q, k, v, heads, kv, dim, causal, tc["attention_multiplier"]),
            b + ".self_attn.o_proj",
            False,
        )
        x = g.add(x, g.mul(y, tc["residual_multiplier"]))
        y = g.mlp(g.rms(x, b + ".post_attention_layernorm", tc["rms_norm_eps"]), b + ".mlp")
        x = g.add(x, g.mul(y, tc["residual_multiplier"]))
        if debug:
            g.output(x, f"text_layer_{i}")
    x = g.rms(x, p + ".norm", tc["rms_norm_eps"])
    x = g.n.add_gather(x, last, 1).get_output(0)
    logits = g.n.add_matrix_multiply(
        x,
        trt.MatrixOperation.NONE,
        g.constant(g.weight(p + ".embed_tokens.weight")[None]),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    g.output(logits, "logits")


def compile_engine(
    weights,
    config,
    mode,
    frames=208,
    capacity=256,
    debug=False,
    verbose=False,
    precision="fp32",
    quant=None,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    n = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Kernel names in the plan show that the projections run as FP8 GEMMs.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    g = Graph(n, weights, precision, quant)
    if mode == "audio":
        audio(g, config, frames, debug)
    elif mode == "text":
        text(g, config, capacity, frames, debug)
    else:
        raise ValueError("granite_speech_plus unknown engine")
    plan = builder.build_serialized_network(n, options)
    if plan is None:
        raise RuntimeError(f"granite_speech_plus {mode} TensorRT build failed")
    return bytes(plan)


def load_weights(root):
    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    raw = {}
    for name in sorted(set(index.values())):
        if Path(name).name != name:
            raise ValueError("granite_speech_plus unsafe weight shard")
        for key, value in load_file(str(root / name)).items():
            if key in raw:
                raise ValueError("granite_speech_plus duplicate checkpoint tensor")
            raw[key] = value
    if raw.keys() != index.keys():
        raise ValueError("granite_speech_plus checkpoint index mismatch")
    weights = {}
    for name, value in raw.items():
        if name.startswith("language_model.model.model."):
            key = "model.language_model." + name[len("language_model.model.model.") :]
        elif name.startswith(("encoder.", "projector.")):
            key = "model." + name
        else:
            key = name
        if key in weights:
            raise ValueError("granite_speech_plus duplicate mapped tensor")
        weights[key] = value
    return weights


def decoder_tokens(processor, size):
    description = json.loads(processor.tokenizer.backend_tokenizer.to_str())
    inverse = {}
    extra = 0
    for byte in range(256):
        direct = 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174
        code = byte if direct else 256 + extra
        if not direct:
            extra += 1
        inverse[chr(code)] = byte
    tokens = [[] for _ in range(size)]
    for piece, index in description["model"]["vocab"].items():
        tokens[index] = [inverse[character] for character in piece]
    for added in description["added_tokens"]:
        tokens[added["id"]] = [] if added["special"] else list(added["content"].encode())
    return tokens


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("granite_speech_plus does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("granite_speech_plus does not support max_prefill_tokens")
    if request.task != "speech_transcription" or request.backend != "trt":
        raise ValueError("granite_speech_plus requires speech_transcription and backend=trt")
    if request.precision not in WORK_TYPES:
        raise ValueError("granite_speech_plus supports bf16 and fp32")
    for name, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
    ):
        if value != default:
            raise NotImplementedError(f"granite_speech_plus does not support {name}")
    if request.max_sequence_length not in (None, 256):
        raise ValueError("granite_speech_plus requires a 256-token profile")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("granite_speech_plus supports quantization none or fp8")
    if request.quantization == "fp8" and request.precision != "bf16":
        raise ValueError("granite_speech_plus FP8 builds require bf16 precision")
    from transformers import GraniteSpeechPlusConfig, GraniteSpeechProcessor
    import torch

    root = Path(request.model_dir)
    c = GraniteSpeechPlusConfig.from_pretrained(root, local_files_only=True).to_dict()
    if (
        c["model_type"] != "granite_speech_plus"
        or c["has_lora_adapter"]
        or c["window_size"] != 15
        or c["downsample_rate"] != 5
        or c["encoder_config"]["input_dim"] != 160
        or c["encoder_config"]["context_size"] != 200
        or c["encoder_config"]["conv_kernel_size"] < 1
        or c["encoder_config"]["conv_kernel_size"] % 2 == 0
        or not c["tie_word_embeddings"]
        or c["projector_config"]["hidden_act"] != "gelu"
        or c["text_config"].get("attention_bias", False)
    ):
        raise ValueError("granite_speech_plus unsupported speech profile")
    text_config = c["text_config"]
    if (c["audio_token_index"], text_config["eos_token_id"], text_config["vocab_size"]) != (
        100352,
        100257,
        100353,
    ):
        raise ValueError("granite_speech_plus requires the native audio, EOS and vocabulary IDs")
    processor = GraniteSpeechProcessor.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    prompt = processor.apply_chat_template(
        [
            dict(
                role="user", content="<|audio|>can you transcribe the speech into a written format?"
            )
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    audio = processor.audio_processor
    if audio.sampling_rate != 16000 or audio.melspec_kwargs != {
        "sample_rate": 16000,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "n_mels": 80,
    }:
        raise ValueError("granite_speech_plus unsupported audio frontend")
    inputs = processor(
        text=prompt,
        audio=torch.zeros(66560, dtype=torch.float32),
        sampling_rate=16000,
        return_tensors="pt",
    )
    if tuple(inputs.input_features.shape) != (1, 208, 160):
        raise ValueError("granite_speech_plus unexpected feature geometry")
    ids = inputs.input_ids[0].tolist()
    if ids.count(c["audio_token_index"]) != 42:
        raise ValueError("granite_speech_plus unexpected audio placeholder count")
    if len(ids) + 128 > 256:
        raise ValueError("granite_speech_plus prompt leaves fewer than 128 output tokens")
    weights = load_weights(root)
    writer.set_header(family="granite_speech_plus", task=request.task, backend=request.backend)
    quant = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        quant = make_quant_context(weights.keys(), c, request.quantization)
    for mode in ("audio", "text"):
        plan = compile_engine(
            weights,
            c,
            mode,
            verbose=request.verbose,
            precision=request.precision,
            # Only the decoder projections are quantized.
            quant=quant if mode == "text" else None,
        )
        writer.add_bytes(mode + ".plan", plan)
    writer.add_bytes("tokenizer.json", processor.tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "frontend.json",
        dict(
            window=audio.mel_filters.spectrogram.window.tolist(),
            mel_filters=audio.mel_filters.mel_scale.fb.T.contiguous().reshape(-1).tolist(),
        ),
    )
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            capacity=256,
            num_samples=66560,
            sample_rate=16000,
            audio_frames=208,
            audio_features=42,
            hidden_size=c["text_config"]["hidden_size"],
            vocab_size=c["text_config"]["vocab_size"],
            audio_token_id=c["audio_token_index"],
            eos_token_id=c["text_config"]["eos_token_id"],
            prompt_ids=ids,
            tokens=decoder_tokens(processor, c["text_config"]["vocab_size"]),
        ),
    )
