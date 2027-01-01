# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T5 + prefix-conditioned MusicGen Melody decoder + 32 kHz EnCodec in TensorRT.

MusicGen Melody prepends the projected chroma conditioning (235 frames; for
text-only generation, the one-hot null chroma ``[1, 0, ..., 0]`` repeated 235
times) and the projected T5 text hidden states directly in front of the delayed
audio codebook embeddings inside a decoder-only causal Transformer (no
cross-attention).

``precision="fp16"`` (the default) runs the decoder self-attention projections in
FP16 and the MLP (``fc1 -> GELU -> fc2``) in BF16 for layers outside
``TF32_LAYERS``. Attention scores/masks/softmax, LayerNorms, residual additions,
embeddings, logits, T5, and EnCodec stay in FP32.
``precision="fp32"`` builds an all-FP32 decoder without TF32.
``quantization="fp8"`` (with ``precision="fp16"``) stores the decoder MLP weights
as FP8 (see ``quantization.py``).
"""

import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np

from .quantization import PROJECTIONS, QUANTIZATIONS, fp8_weight_linear
from .support import describe


TEXT_LENGTH = 64
PRECISIONS = ("fp16", "fp32")
TF32_LAYERS = (0, 1, 46, 47)
SAMPLES_PER_FRAME = 640


def _field_or_default(mapping, key, default):
    if key not in mapping:
        return default
    return mapping[key]


def _require_int(mapping, key, expected, default=None):
    val = mapping[key] if key in mapping else default
    if type(val) is not int or val != expected:
        raise ValueError(f"MusicGen Melody expected {key}={expected}, got {val!r}")
    return val


def _require_bool(mapping, key, expected, default=None):
    val = mapping[key] if key in mapping else default
    if type(val) is not bool or val is not expected:
        raise ValueError(f"MusicGen Melody expected {key}={expected}, got {val!r}")
    return val


def _require_finite_float(mapping, key, default=None):
    val = mapping[key] if key in mapping else default
    if type(val) not in (int, float) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"MusicGen Melody expected positive finite {key}, got {val!r}")
    with np.errstate(over="ignore", under="ignore"):
        val32 = float(np.float32(val))
    if not math.isfinite(val32) or val32 <= 0.0:
        raise ValueError(
            f"MusicGen Melody {key}={val!r} is not positive and finite in FP32 ({val32!r})"
        )
    return val32


def relative_buckets(length, buckets=32, distance=128):
    relative = np.arange(length, dtype=np.int64)[None, :] - np.arange(length, dtype=np.int64)[:, None]
    half = buckets // 2
    result = (relative > 0).astype(np.int32) * half
    absolute = np.abs(relative)
    exact = half // 2
    large = exact + (
        np.log(np.maximum(absolute, exact).astype(np.float64) / float(exact))
        / math.log(float(distance) / float(exact))
        * (half - exact)
    ).astype(np.int32)
    return result + np.where(absolute < exact, absolute.astype(np.int32), np.minimum(large, half - 1))


def sinusoidal_positions(num_embeddings, embedding_dim):
    """Match ``MusicgenMelodySinusoidalPositionalEmbedding.get_embedding``."""
    if embedding_dim <= 0 or embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim must be a positive even integer, got {embedding_dim}")
    half_dim = embedding_dim // 2
    scale = np.float32(-math.log(10000.0) / float(half_dim - 1))
    freq = np.exp(np.arange(half_dim, dtype=np.float32) * scale)
    phase = np.arange(num_embeddings, dtype=np.float32)[:, None] * freq[None, :]
    return np.concatenate((np.cos(phase), np.sin(phase)), axis=1).astype(np.float32)


def weight_norm_conv_weight(weight_v, weight_g):
    """Materialize PyTorch weight-normed Conv1d / ConvTranspose1d weights in FP64."""
    v = np.asarray(weight_v, dtype=np.float64)
    g = np.asarray(weight_g, dtype=np.float64)
    if v.ndim != 3 or g.ndim != 3 or g.shape != (v.shape[0], 1, 1):
        raise ValueError(f"Invalid weight_norm shapes: weight_v={v.shape}, weight_g={g.shape}")
    norm = np.sqrt(np.sum(v * v, axis=(1, 2), keepdims=True))
    if not np.isfinite(norm).all() or np.any(norm == 0.0):
        raise ValueError("MusicGen Melody codec weight_norm has zero or non-finite channel norm")
    weight = (v * (g / norm)).astype(np.float32)
    if not np.isfinite(weight).all():
        raise ValueError("MusicGen Melody codec weight_norm produced non-finite weights")
    return weight


def expected_tensor_shapes(config):
    """Exact checkpoint tensor shapes required by this family's three engines."""
    c_dec = config["decoder"]
    c_txt = config["text_encoder"]
    c_aud = config["audio_encoder"]
    h = _field_or_default(c_dec, "hidden_size", 1024)
    ffn = _field_or_default(c_dec, "ffn_dim", 4096)
    codebooks = _field_or_default(c_dec, "num_codebooks", 4)
    vocab = _field_or_default(c_dec, "vocab_size", 2048)
    dec_layers = _field_or_default(c_dec, "num_hidden_layers", 24)
    d_model = _field_or_default(c_txt, "d_model", 512)
    d_ff = _field_or_default(c_txt, "d_ff", 2048)
    t_vocab = _field_or_default(c_txt, "vocab_size", 32128)
    t_heads = _field_or_default(c_txt, "num_heads", 8)
    t_layers = _field_or_default(c_txt, "num_layers", 6)
    t_buckets = _field_or_default(c_txt, "relative_attention_num_buckets", 32)
    num_chroma = _field_or_default(config, "num_chroma", 12)
    aud_h = _field_or_default(c_aud, "hidden_size", 128)
    aud_cb = _field_or_default(c_aud, "codebook_size", 1024)

    shapes = {
        "enc_to_dec_proj.weight": (h, d_model),
        "enc_to_dec_proj.bias": (h,),
        "audio_enc_to_dec_proj.weight": (h, num_chroma),
        "audio_enc_to_dec_proj.bias": (h,),
        "text_encoder.shared.weight": (t_vocab, d_model),
        "text_encoder.encoder.final_layer_norm.weight": (d_model,),
        "text_encoder.encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": (
            t_buckets,
            t_heads,
        ),
        "decoder.model.decoder.layer_norm.weight": (h,),
        "decoder.model.decoder.layer_norm.bias": (h,),
    }
    for i in range(t_layers):
        p = f"text_encoder.encoder.block.{i}"
        shapes[f"{p}.layer.0.layer_norm.weight"] = (d_model,)
        for key in ("q", "k", "v", "o"):
            shapes[f"{p}.layer.0.SelfAttention.{key}.weight"] = (d_model, d_model)
        shapes[f"{p}.layer.1.layer_norm.weight"] = (d_model,)
        shapes[f"{p}.layer.1.DenseReluDense.wi.weight"] = (d_ff, d_model)
        shapes[f"{p}.layer.1.DenseReluDense.wo.weight"] = (d_model, d_ff)
    for i in range(codebooks):
        shapes[f"decoder.model.decoder.embed_tokens.{i}.weight"] = (vocab + 1, h)
        shapes[f"decoder.lm_heads.{i}.weight"] = (vocab, h)
    for i in range(dec_layers):
        p = f"decoder.model.decoder.layers.{i}"
        shapes[f"{p}.self_attn_layer_norm.weight"] = (h,)
        shapes[f"{p}.self_attn_layer_norm.bias"] = (h,)
        for key in ("q", "k", "v", "out"):
            shapes[f"{p}.self_attn.{key}_proj.weight"] = (h, h)
        shapes[f"{p}.final_layer_norm.weight"] = (h,)
        shapes[f"{p}.final_layer_norm.bias"] = (h,)
        shapes[f"{p}.fc1.weight"] = (ffn, h)
        shapes[f"{p}.fc2.weight"] = (h, ffn)
    for i in range(codebooks):
        shapes[f"audio_encoder.quantizer.layers.{i}.codebook.embed"] = (aud_cb, aud_h)

    def add_conv(key, out_c, in_c, kernel, transpose=False):
        prefix = f"audio_encoder.decoder.{key}.conv"
        if transpose:
            shapes[f"{prefix}.weight_v"] = (in_c, out_c, kernel)
            shapes[f"{prefix}.weight_g"] = (in_c, 1, 1)
        else:
            shapes[f"{prefix}.weight_v"] = (out_c, in_c, kernel)
            shapes[f"{prefix}.weight_g"] = (out_c, 1, 1)
        shapes[f"{prefix}.bias"] = (out_c,)

    ratios = _field_or_default(c_aud, "upsampling_ratios", [8, 5, 4, 2])
    num_filters = _field_or_default(c_aud, "num_filters", 32)
    kernel_size = _field_or_default(c_aud, "kernel_size", 7)
    num_lstm_layers = _field_or_default(c_aud, "num_lstm_layers", 2)
    compress = _field_or_default(c_aud, "compress", 2)
    residual_kernel_size = _field_or_default(c_aud, "residual_kernel_size", 3)
    last_kernel_size = _field_or_default(c_aud, "last_kernel_size", 7)
    audio_channels = _field_or_default(c_aud, "audio_channels", 1)

    channels = num_filters * (2 ** len(ratios))
    add_conv("layers.0", channels, aud_h, kernel_size)
    for i in range(num_lstm_layers):
        p = "audio_encoder.decoder.layers.1.lstm"
        shapes[f"{p}.weight_ih_l{i}"] = (4 * channels, channels)
        shapes[f"{p}.weight_hh_l{i}"] = (4 * channels, channels)
        shapes[f"{p}.bias_ih_l{i}"] = (4 * channels,)
        shapes[f"{p}.bias_hh_l{i}"] = (4 * channels,)
    cur = channels
    for stage, ratio in enumerate(ratios):
        idx = 3 + stage * 3
        nxt = cur // 2
        add_conv(f"layers.{idx}", nxt, cur, ratio * 2, transpose=True)
        mid = nxt // compress
        add_conv(f"layers.{idx + 1}.block.1", mid, nxt, residual_kernel_size)
        add_conv(f"layers.{idx + 1}.block.3", nxt, mid, 1)
        cur = nxt
    add_conv("layers.15", audio_channels, cur, last_kernel_size)
    return shapes


def _open_safetensors(root, required_shapes):
    """Load and validate required FP32 tensors from sharded or single safetensors."""
    from safetensors import safe_open

    _ = ml_dtypes.bfloat16
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Invalid model.safetensors.index.json: missing weight_map")
        missing = [name for name in required_shapes if name not in weight_map]
        if missing:
            raise ValueError(f"Missing required safetensors keys: {missing[:5]}")
        by_shard = {}
        for name in required_shapes:
            shard_name = weight_map[name]
            if (
                not isinstance(shard_name, str)
                or not shard_name.endswith(".safetensors")
                or "/" in shard_name
                or "\\" in shard_name
                or Path(shard_name).name != shard_name
            ):
                raise ValueError(f"Invalid safetensors shard path: {shard_name!r}")
            shard_path = root / shard_name
            if not shard_path.is_file():
                raise ValueError(f"Invalid safetensors shard path: {shard_name!r}")
            by_shard.setdefault(shard_path, []).append(name)
        shard_groups = by_shard.items()
    else:
        single = root / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(
                f"MusicGen Melody checkpoint must contain model.safetensors.index.json or "
                f"model.safetensors: {root}"
            )
        shard_groups = [(single, list(required_shapes))]

    state = {}
    for shard_path, names in shard_groups:
        with safe_open(str(shard_path), framework="numpy") as reader:
            available = set(reader.keys())
            for name in names:
                if name not in available:
                    raise ValueError(f"Tensor {name!r} missing from {shard_path.name}")
                expected_shape = required_shapes[name]
                # Validate header metadata before materializing tensor data.
                tensor_slice = reader.get_slice(name)
                slice_dtype = tensor_slice.get_dtype()
                if slice_dtype != "F32":
                    raise ValueError(f"Tensor {name!r} expected float32 (F32), got {slice_dtype}")
                slice_shape = tuple(tensor_slice.get_shape())
                if slice_shape != expected_shape:
                    raise ValueError(
                        f"Tensor {name!r} expected shape {expected_shape}, got {slice_shape}"
                    )
                arr = reader.get_tensor(name)
                if arr.dtype != np.float32:
                    raise ValueError(f"Tensor {name!r} expected float32, got {arr.dtype}")
                if tuple(arr.shape) != expected_shape:
                    raise ValueError(
                        f"Tensor {name!r} expected shape {expected_shape}, got {tuple(arr.shape)}"
                    )
                if not np.isfinite(arr).all():
                    raise ValueError(f"Tensor {name!r} contains non-finite values")
                state[name] = np.ascontiguousarray(arr, dtype=np.float32)
    return state


def build_text(state, config, verbose):
    import tensorrt as trt
    from .graph import Graph

    g = Graph(verbose)
    n = g.net
    c = config["text_encoder"]
    heads = c["num_heads"]
    eps = _require_finite_float(c, "layer_norm_epsilon", 1e-6)
    buckets = _field_or_default(c, "relative_attention_num_buckets", 32)
    max_dist = _field_or_default(c, "relative_attention_max_distance", 128)
    ids = n.add_input("input_ids", trt.int32, (1, TEXT_LENGTH))
    mask = n.add_input("attention_mask", trt.float32, (1, 1, 1, TEXT_LENGTH))
    x = n.add_gather(g.const(state["text_encoder.shared.weight"]), ids, 0).get_output(0)
    bucket = relative_buckets(TEXT_LENGTH, buckets, max_dist)
    table = state[
        "text_encoder.encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
    ]
    bias = table[bucket].transpose(2, 0, 1)[None]
    mask = g.op(mask, g.const(bias))
    for i in range(c["num_layers"]):
        p = f"text_encoder.encoder.block.{i}"
        y = g.norm(x, state[p + ".layer.0.layer_norm.weight"], epsilon=eps)
        q, k, v = [
            g.linear(y, state[p + f".layer.0.SelfAttention.{key}.weight"])
            for key in ("q", "k", "v")
        ]
        y = g.attention(q, k, v, heads, mask, 1.0, fp32_math=True)
        x = g.op(x, g.linear(y, state[p + ".layer.0.SelfAttention.o.weight"]))
        y = g.norm(x, state[p + ".layer.1.layer_norm.weight"], epsilon=eps)
        y = g.linear(y, state[p + ".layer.1.DenseReluDense.wi.weight"])
        y = n.add_activation(y, trt.ActivationType.RELU).get_output(0)
        x = g.op(x, g.linear(y, state[p + ".layer.1.DenseReluDense.wo.weight"]))
    x = g.norm(x, state["text_encoder.encoder.final_layer_norm.weight"], epsilon=eps)
    x = g.linear(x, state["enc_to_dec_proj.weight"], state["enc_to_dec_proj.bias"])
    return g.finish(x, "encoder_hidden_states")


def select_tail(graph, audio_mask, audio_emb, text_padded):
    """Select audio vs text embeddings without 0/1 multiplication (avoids 0 * inf = NaN)."""
    import tensorrt as trt

    zero_i32 = graph.const(np.zeros((1, 1, 1), dtype=np.int32), np.int32)
    is_audio = graph.op(audio_mask, zero_i32, trt.ElementWiseOperation.GREATER)
    return graph.net.add_select(is_audio, audio_emb, text_padded).get_output(0)


def build_decoder(state, config, length, verbose, precision="fp16", quantization=None):
    import tensorrt as trt
    from .graph import Graph

    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported MusicGen Melody precision: {precision}")
    if quantization is not None and (quantization not in QUANTIZATIONS or precision != "fp16"):
        raise ValueError("MusicGen Melody supports quantization=fp8 with precision=fp16 only")
    half = precision == "fp16"
    g = Graph(
        verbose,
        tf32=half,
        optimization_level=3 if half else 1,
        detailed=quantization is not None,
    )
    n = g.net
    c = config["decoder"]
    h = _field_or_default(c, "hidden_size", 1024)
    heads = _field_or_default(c, "num_attention_heads", 16)
    codebooks = _field_or_default(c, "num_codebooks", 4)
    num_layers = _field_or_default(c, "num_hidden_layers", 24)
    chroma_length = _field_or_default(config, "chroma_length", 235)
    tail_length = TEXT_LENGTH + length
    total_length = chroma_length + tail_length
    max_pos = _field_or_default(c, "max_position_embeddings", 2048)
    if total_length > max_pos:
        raise ValueError(
            f"MusicGen Melody total sequence length {total_length} exceeds "
            f"max_position_embeddings {max_pos}"
        )

    ids = n.add_input("audio_ids", trt.int32, (2, codebooks, tail_length))
    text_hidden = n.add_input("text_hidden_states", trt.float32, (2, TEXT_LENGTH, h))
    audio_mask = n.add_input("audio_mask", trt.int32, (1, tail_length, 1))
    position = n.add_input("position", trt.int32, (1,))
    root = "decoder.model.decoder"

    # Null audio chroma conditioning: audio_enc_to_dec_proj([1, 0, ..., 0]) repeated chroma_length.
    null_chroma = (
        state["audio_enc_to_dec_proj.weight"][:, 0].astype(np.float64)
        + state["audio_enc_to_dec_proj.bias"].astype(np.float64)
    ).astype(np.float32)
    chroma = g.broadcast(g.const(null_chroma.reshape(1, 1, h)), (2, chroma_length, h))

    # Pad text_hidden_states (2, TEXT_LENGTH, h) to (2, tail_length, h) with trailing zeros.
    zeros = g.broadcast(g.const(np.zeros((1, 1, 1), dtype=np.float32)), (2, length, h))
    text_cat = n.add_concatenation([text_hidden, zeros])
    text_cat.axis = 1
    text_padded = text_cat.get_output(0)

    embeddings = []
    for i in range(codebooks):
        tokens = n.add_slice(ids, (0, i, 0), (2, 1, tail_length), (1, 1, 1)).get_output(0)
        tokens = g.reshape(tokens, (2, tail_length))
        embeddings.append(
            n.add_gather(g.const(state[root + f".embed_tokens.{i}.weight"]), tokens, 0).get_output(
                0
            )
        )
    audio_emb = embeddings[0]
    for y in embeddings[1:]:
        audio_emb = g.op(audio_emb, y)
    tail = select_tail(g, audio_mask, audio_emb, text_padded)

    seq_cat = n.add_concatenation([chroma, tail])
    seq_cat.axis = 1
    x = seq_cat.get_output(0)

    pos_emb = sinusoidal_positions(total_length, h)[None]
    x = g.op(x, g.const(pos_emb))

    causal = np.where(
        np.arange(total_length)[None, :] > np.arange(total_length)[:, None],
        np.finfo(np.float32).min,
        0.0,
    ).astype(np.float32)[None, None]
    causal_mask = g.const(causal)

    for i in range(num_layers):
        p = root + f".layers.{i}"
        dtype = trt.float16 if half and i not in TF32_LAYERS else trt.float32
        # BF16 (FP32 accumulation, FP32 range) for the MLP: FP16 risks pre-GELU overflow
        # and loses accuracy in the 6144-wide down projection.
        mlp_dtype = trt.bfloat16 if half and i not in TF32_LAYERS else trt.float32
        y = g.norm(
            x,
            state[p + ".self_attn_layer_norm.weight"],
            state[p + ".self_attn_layer_norm.bias"],
            epsilon=1e-5,
        )
        q, k, v = [
            g.linear(y, state[p + f".self_attn.{key}_proj.weight"], dtype=dtype)
            for key in ("q", "k", "v")
        ]
        # Keep attention scores, causal mask, softmax, and value aggregation in FP32.
        y = g.attention(q, k, v, heads, causal_mask, (h // heads) ** -0.5, fp32_math=True)
        y = g.linear(y, state[p + ".self_attn.out_proj.weight"], dtype=dtype)
        x = g.op(x, g.cast(y, trt.float32))

        y = g.norm(
            x,
            state[p + ".final_layer_norm.weight"],
            state[p + ".final_layer_norm.bias"],
            epsilon=1e-5,
        )
        for key in ("fc1", "fc2"):
            weight = state[p + f".{key}.weight"]
            if quantization == "fp8" and key in PROJECTIONS:
                # FP8 weight, BF16 activation and math in every layer (edge layers included).
                y = fp8_weight_linear(g, y, weight)
            else:
                y = g.linear(y, weight, dtype=mlp_dtype)
            if key == "fc1":
                y = n.add_activation(y, trt.ActivationType.GELU_ERF).get_output(0)
        x = g.op(x, g.cast(y, trt.float32))

    x = g.norm(
        x, state[root + ".layer_norm.weight"], state[root + ".layer_norm.bias"], epsilon=1e-5
    )
    x = n.add_gather(x, position, 1).get_output(0)
    # Keep codebook logits in FP32 to avoid FP16 logit overflow/rounding before CFG.
    logits = [
        g.linear(x, state[f"decoder.lm_heads.{i}.weight"], dtype=trt.float32)
        for i in range(codebooks)
    ]
    concat = n.add_concatenation(logits)
    concat.axis = 1
    return g.finish(concat.get_output(0), "logits")


def build_codec(state, config, frames, verbose):
    import tensorrt as trt
    from .graph import Graph

    g = Graph(verbose)
    n = g.net
    c = config["audio_encoder"]
    codes = n.add_input("audio_codes", trt.int32, (4, frames))
    parts = []
    for i in range(4):
        ids = n.add_slice(codes, (i, 0), (1, frames), (1, 1)).get_output(0)
        table = state[f"audio_encoder.quantizer.layers.{i}.codebook.embed"]
        parts.append(n.add_gather(g.const(table), ids, 0).get_output(0))
    x = parts[0]
    for part in parts[1:]:
        x = g.op(x, part)
    aud_h = _field_or_default(c, "hidden_size", 128)
    x = g.reshape(x, (1, frames, aud_h), (0, 2, 1))

    def conv(x, key, stride=1, transpose=False):
        key = "audio_encoder.decoder." + key + ".conv"
        weight = weight_norm_conv_weight(state[key + ".weight_v"], state[key + ".weight_g"])
        kernel = weight.shape[-1]
        padding = kernel - stride
        right, left = padding // 2, padding - padding // 2
        if not transpose and padding:
            x = g.pad(x, left, right)
        x = g.conv(x, weight, state[key + ".bias"], stride, transpose)
        if transpose:
            x = n.add_slice(
                x, (0, 0, left), (1, x.shape[1], x.shape[2] - padding), (1, 1, 1)
            ).get_output(0)
        return x

    def elu(x):
        layer = n.add_activation(x, trt.ActivationType.ELU)
        layer.alpha = 1.0
        return layer.get_output(0)

    x = conv(x, "layers.0")
    channels = x.shape[1]
    y = g.reshape(x, (1, channels, frames), (0, 2, 1))
    residual = y
    num_lstm_layers = _field_or_default(c, "num_lstm_layers", 2)
    upsampling_ratios = _field_or_default(c, "upsampling_ratios", [8, 5, 4, 2])
    for i in range(num_lstm_layers):
        p = "audio_encoder.decoder.layers.1.lstm"
        y = g.lstm(
            y,
            *[
                state[p + f".{key}_l{i}"]
                for key in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
            ],
        )
    x = g.reshape(g.op(y, residual), (1, frames, channels), (0, 2, 1))
    for stage, ratio in enumerate(upsampling_ratios):
        index = 3 + stage * 3
        x = conv(elu(x), f"layers.{index}", ratio, True)
        y = conv(elu(x), f"layers.{index + 1}.block.1")
        y = conv(elu(y), f"layers.{index + 1}.block.3")
        x = g.op(x, y)
    x = conv(elu(x), "layers.15")
    return g.finish(x, "waveform")


def validate_request(
    *,
    backend,
    context_parallel_size,
    dynamic_kv_cache,
    fp32_layers,
    image_height,
    image_width,
    max_batch_size,
    max_sequence_length,
    mtp_seq_len,
    precision,
    quantization,
    task,
    tensor_parallel_size,
    video_num_frames,
):
    if task != "text_to_audio" or backend != "trt":
        raise ValueError("MusicGen Melody requires task=text_to_audio and backend=trt")
    if precision not in PRECISIONS:
        raise ValueError("MusicGen Melody supports precision fp16 (default) or fp32")
    if tensor_parallel_size != 1 or context_parallel_size != 1:
        raise ValueError("MusicGen Melody currently supports one GPU only")
    if dynamic_kv_cache:
        raise NotImplementedError("musicgen_melody does not support dynamic_kv_cache")
    if max_batch_size != 1:
        raise ValueError("MusicGen Melody supports batch size one with a bounded causal sequence")
    if quantization not in (None, "none") and (
        quantization not in QUANTIZATIONS or precision != "fp16"
    ):
        raise ValueError("MusicGen Melody supports quantization=fp8 with precision=fp16 only")
    if fp32_layers or mtp_seq_len is not None:
        raise ValueError("MusicGen Melody does not support mixed precision or MTP")
    if any(value is not None for value in (image_height, image_width, video_num_frames)):
        raise ValueError("MusicGen Melody does not accept image or video build options")
    if max_sequence_length is None:
        length = 256
    else:
        if type(max_sequence_length) is not int:
            raise ValueError("MusicGen Melody max_sequence_length must be an integer")
        length = max_sequence_length
    if not 11 <= length <= 1504:
        raise ValueError("MusicGen Melody max_sequence_length must be in [11, 1504]")
    return length


def validate_config(config):
    from tensorrt_model_connect.model_support import ModelMetadata

    if describe(ModelMetadata(config, {})) is None:
        raise ValueError("MusicGen Melody requires the mono facebook/musicgen-melody architecture")
    a, t, d = (config[key] for key in ("audio_encoder", "text_encoder", "decoder"))
    _require_bool(a, "use_causal_conv", False, default=True)
    _require_bool(a, "use_conv_shortcut", False, default=True)
    _require_bool(a, "normalize", False, default=False)
    ratios = _field_or_default(a, "upsampling_ratios", [8, 5, 4, 2])
    if (
        not isinstance(ratios, list)
        or not all(type(r) is int for r in ratios)
        or ratios != [8, 5, 4, 4]
    ):
        raise ValueError("MusicGen Melody requires audio_encoder.upsampling_ratios == [8, 5, 4, 4]")
    _require_int(a, "num_residual_layers", 1, default=1)
    _require_int(a, "num_filters", 64, default=32)
    _require_int(a, "num_lstm_layers", 2, default=2)
    _require_int(a, "kernel_size", 7, default=7)
    _require_int(a, "last_kernel_size", 7, default=7)
    _require_int(a, "residual_kernel_size", 3, default=3)
    _require_int(a, "compress", 2, default=2)
    if _field_or_default(a, "norm_type", "weight_norm") != "weight_norm":
        raise ValueError("MusicGen Melody requires audio_encoder.norm_type == 'weight_norm'")
    if _field_or_default(a, "pad_mode", "reflect") != "reflect":
        raise ValueError("MusicGen Melody requires audio_encoder.pad_mode == 'reflect'")
    _require_int(t, "relative_attention_num_buckets", 32, default=32)
    _require_int(t, "relative_attention_max_distance", 128, default=128)
    _require_finite_float(t, "layer_norm_epsilon", default=1e-6)
    if _field_or_default(t, "dense_act_fn", "relu") != "relu":
        raise ValueError("MusicGen Melody requires text_encoder.dense_act_fn == 'relu'")
    _require_bool(t, "is_gated_act", False, default=False)
    _require_bool(d, "scale_embedding", False, default=False)
    _require_bool(d, "add_cross_attention", False, default=False)


_MAX_GENERATION_CONFIG_BYTES = 1024 * 1024


def validate_generation_config(root):
    gen_path = root / "generation_config.json"
    if not gen_path.is_file():
        return
    with gen_path.open("rb") as fh:
        raw = fh.read(_MAX_GENERATION_CONFIG_BYTES + 1)
    if len(raw) > _MAX_GENERATION_CONFIG_BYTES:
        raise ValueError("MusicGen Melody generation_config.json exceeds 1 MiB size limit")
    gen = json.loads(raw.decode("utf-8"))
    if not isinstance(gen, dict):
        raise ValueError("MusicGen Melody generation_config.json must be a JSON object")
    for key in ("bos_token_id", "decoder_start_token_id", "pad_token_id"):
        if key in gen and gen[key] is not None:
            if type(gen[key]) is not int or gen[key] != 2048:
                raise ValueError(
                    f"MusicGen Melody generation_config.json requires {key}=2048, got {gen[key]!r}"
                )
    if gen.get("eos_token_id") is not None:
        raise ValueError(
            "MusicGen Melody fixed-length schedule does not support generation_config.eos_token_id"
        )


def _validate_tokenizer_backend_layout(backend, text_vocab_size):
    model_cfg = backend.get("model")
    if not isinstance(model_cfg, dict) or model_cfg.get("type") != "Unigram":
        raise ValueError("MusicGen Melody requires a Unigram tokenizer backend")
    base_vocab = model_cfg.get("vocab")
    if not isinstance(base_vocab, list) or not base_vocab:
        raise ValueError("MusicGen Melody tokenizer has empty or invalid base vocab")
    norm = backend.get("normalizer")
    if norm is not None:
        if not isinstance(norm, dict):
            raise ValueError("Invalid MusicGen Melody tokenizer normalizer")
        ntype = norm.get("type")
        if ntype == "Sequence":
            items = norm.get("normalizers")
            if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
                raise ValueError("Unsupported MusicGen Melody tokenizer normalizer sequence")
            if items[0].get("type") != "Precompiled":
                raise ValueError("Unsupported MusicGen Melody tokenizer normalizer")
        elif ntype != "Precompiled":
            raise ValueError(f"Unsupported MusicGen Melody tokenizer normalizer: {ntype!r}")
    pt = backend.get("pre_tokenizer")
    if not isinstance(pt, dict) or pt.get("type") != "Sequence":
        raise ValueError("Unsupported MusicGen Melody tokenizer pre_tokenizer")
    pts = pt.get("pretokenizers")
    if (
        not isinstance(pts, list)
        or len(pts) != 2
        or not isinstance(pts[0], dict)
        or not isinstance(pts[1], dict)
        or pts[0].get("type") != "WhitespaceSplit"
        or pts[1].get("type") != "Metaspace"
    ):
        raise ValueError("Unsupported MusicGen Melody tokenizer pre_tokenizer sequence")
    ms = pts[1]
    if (
        ms.get("replacement", "\u2581") != "\u2581"
        or ms.get("add_prefix_space", True) is not True
        or ms.get("prepend_scheme", "always") != "always"
        or ms.get("split", True) is not True
    ):
        raise ValueError("Unsupported MusicGen Melody tokenizer Metaspace settings")
    added = backend.get("added_tokens") or []
    for tok in added:
        if not isinstance(tok, dict):
            raise ValueError("Invalid added_tokens entry in tokenizer")
        for flag in ("lstrip", "rstrip", "normalized", "single_word"):
            if tok.get(flag, False) is not False:
                raise ValueError(f"Unsupported tokenizer added_token flag: {flag}")
    max_id = len(base_vocab) - 1
    extra_ids = sorted(
        tok["id"]
        for tok in added
        if isinstance(tok, dict) and type(tok.get("id")) is int and tok["id"] >= len(base_vocab)
    )
    if extra_ids:
        expected = list(range(len(base_vocab), len(base_vocab) + len(extra_ids)))
        if extra_ids != expected:
            raise ValueError("MusicGen Melody tokenizer added_tokens IDs are not contiguous")
        max_id = extra_ids[-1]
    if max_id + 1 > text_vocab_size:
        raise ValueError(
            f"MusicGen Melody tokenizer vocab size {max_id + 1} exceeds "
            f"text_encoder.vocab_size {text_vocab_size}"
        )


def validate_tokenizer(root, text_vocab_size):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    backend_str = tokenizer.backend_tokenizer.to_str()
    backend = json.loads(backend_str)
    _validate_tokenizer_backend_layout(backend, text_vocab_size)
    return backend_str.encode("utf-8")


def write_tokenizer(root, writer, text_vocab_size=32128):
    backend_bytes = validate_tokenizer(root, text_vocab_size)
    writer.add_bytes("tokenizer.json", backend_bytes)
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        writer.add_bytes(name, (root / name).read_bytes())


def build(request, writer):
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("musicgen_melody does not support max_prefill_tokens")
    length = validate_request(
        backend=request.backend,
        context_parallel_size=request.context_parallel_size,
        dynamic_kv_cache=request.dynamic_kv_cache,
        fp32_layers=request.fp32_layers,
        image_height=request.image_height,
        image_width=request.image_width,
        max_batch_size=request.max_batch_size,
        max_sequence_length=request.max_sequence_length,
        mtp_seq_len=request.mtp_seq_len,
        precision=request.precision,
        quantization=request.quantization,
        task=request.task,
        tensor_parallel_size=request.tensor_parallel_size,
        video_num_frames=request.video_num_frames,
    )
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    validate_config(config)
    validate_generation_config(root)
    text_vocab_size = _field_or_default(config["text_encoder"], "vocab_size", 32128)
    # Validate tokenizer vocabulary against text embedding rows before compiling engines.
    validate_tokenizer(root, text_vocab_size)
    required_shapes = expected_tensor_shapes(config)
    state = _open_safetensors(root, required_shapes)
    d = config["decoder"]
    chroma_length = _field_or_default(config, "chroma_length", 235)
    codebooks = _field_or_default(d, "num_codebooks", 4)
    vocab_size = _field_or_default(d, "vocab_size", 2048)
    pad_token_id = _field_or_default(d, "pad_token_id", 2048)

    quantization = None if request.quantization in (None, "none") else request.quantization
    writer.set_header(family="musicgen_melody", task=request.task, backend=request.backend)
    decoder_options = {"precision": request.precision, "quantization": quantization}
    for name, function, args, options in (
        ("text.plan", build_text, (), {}),
        ("decoder.plan", build_decoder, (length,), decoder_options),
        ("codec.plan", build_codec, (length - codebooks,), {}),
    ):
        print(f"[musicgen_melody] Building {name}", flush=True)
        writer.add_bytes(name, function(state, config, *args, request.verbose, **options))
    writer.add_json(
        "runtime.json",
        {
            "sequence_length": length,
            "audio_frames": length - codebooks,
            "text_length": TEXT_LENGTH,
            "chroma_length": chroma_length,
            "tail_length": TEXT_LENGTH + length,
            "hidden_size": d["hidden_size"],
            "text_vocab_size": text_vocab_size,
            "codebooks": codebooks,
            "vocab_size": vocab_size,
            "pad_token_id": pad_token_id,
            "sample_rate": config["audio_encoder"]["sampling_rate"],
            "samples_per_frame": SAMPLES_PER_FRAME,
        },
    )
    write_tokenizer(root, writer, text_vocab_size=text_vocab_size)
