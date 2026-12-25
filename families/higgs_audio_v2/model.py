# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Higgs dual-FFN causal speech generation and acoustic codec TensorRT graphs."""

import json
from pathlib import Path
import ml_dtypes  # noqa: F401 -- register checkpoint NumPy dtypes
import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt
from .graph import Graph
from .codec import Graph as CodecGraph


# Build precision -> TensorRT dtype of the decoder GEMMs. The acoustic decoder stays float32.
DECODER_DTYPES = {"fp16": trt.float16, "fp32": trt.float32}


def inverse_frequencies(c):
    rope = c["rope_parameters"]
    dim = c["head_dim"]
    inv = np.float32(1) / (
        np.float32(rope["rope_theta"]) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))
    )
    if rope["rope_type"] == "default":
        return inv
    if rope["rope_type"] != "llama3":
        raise ValueError("higgs_audio_v2 unsupported rotary topology")
    wavelength = np.float32(2 * np.pi) / inv
    low = np.float32(rope["original_max_position_embeddings"] / rope["low_freq_factor"])
    high = np.float32(rope["original_max_position_embeddings"] / rope["high_freq_factor"])
    scaled = np.where(wavelength > low, inv / np.float32(rope["factor"]), inv)
    smooth = (
        np.float32(rope["original_max_position_embeddings"]) / wavelength
        - np.float32(rope["low_freq_factor"])
    ) / np.float32(rope["high_freq_factor"] - rope["low_freq_factor"])
    interpolated = (np.float32(1) - smooth) * scaled / np.float32(rope["factor"]) + smooth * scaled
    return np.where((wavelength >= high) & (wavelength <= low), interpolated, scaled)


def decoder(g, c, capacity=512, debug=False):
    """The causal dual-FFN decoder.

    The residual stream and the RMS norms stay float32. With a 16-bit ``g.dtype`` the
    embeddings, projections, rotary embedding, attention and feed-forward blocks run in that
    dtype; the logits are float32.
    """
    p = "model"
    heads, kv, dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    channels, vocab = c["num_codebooks"], c["codebook_size"]
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    audio = g.n.add_input("audio_ids", trt.int32, (1, capacity, channels))
    last = g.n.add_input("last_index", trt.int32, (1,))
    mask = g.n.add_elementwise(
        ids, g.constant([[c["audio_token_id"]]], np.int32), trt.ElementWiseOperation.EQUAL
    ).get_output(0)
    delayed = g.n.add_elementwise(
        ids, g.constant([[c["audio_delay_token_id"]]], np.int32), trt.ElementWiseOperation.EQUAL
    ).get_output(0)
    mask = g.n.add_elementwise(mask, delayed, trt.ElementWiseOperation.OR).get_output(0)
    mask = g.reshape(mask, (1, capacity, 1))
    offsets = g.constant((np.arange(channels) * vocab)[None, None], np.int32)
    indices = g.n.add_elementwise(audio, offsets, trt.ElementWiseOperation.SUM).get_output(0)
    embedded = g.n.add_gather(
        g.typed(g.weight(p + ".embed_audio_tokens.embed_audio_tokens.weight")), indices, 0
    ).get_output(0)
    embedded = g.n.add_reduce(
        g.cast(embedded, trt.float32), trt.ReduceOperation.SUM, 4, False
    ).get_output(0)
    words = g.n.add_gather(g.typed(g.weight(p + ".embed_tokens.weight")), ids, 0).get_output(0)
    x = g.n.add_select(mask, embedded, g.cast(words, trt.float32)).get_output(0)
    angles = np.tile(
        np.arange(capacity, dtype=np.float32)[:, None] * inverse_frequencies(c)[None], (1, 2)
    )[None, :, None]
    cos, sin = g.typed(np.cos(angles)), g.typed(np.sin(angles))
    # -1e30 overflows float16; any large negative bias gives zero probability.
    blocked = -1e30 if g.dtype != trt.float16 else -3e4
    causal = g.typed(np.triu(np.full((1, 1, capacity, capacity), blocked, np.float32), 1))

    def select(audio_value, text_value):
        return g.n.add_select(mask, audio_value, text_value).get_output(0)

    def rotate(value, nh):
        value = g.reshape(value, (1, capacity, nh, dim))
        a = g.slice(value, (0, 0, 0, 0), (1, capacity, nh, dim // 2))
        b = g.slice(value, (0, 0, 0, dim // 2), (1, capacity, nh, dim // 2))
        return g.reshape(
            g.add(g.mul(value, cos), g.mul(g.cat([g.mul(b, -1), a], 3), sin)),
            (1, capacity, nh * dim),
        )

    for i in range(c["num_hidden_layers"]):
        b = f"{p}.layers.{i}"
        y = g.low(
            select(
                g.rms(x, b + ".audio_input_layernorm", c["rms_norm_eps"]),
                g.rms(x, b + ".input_layernorm", c["rms_norm_eps"]),
            )
        )
        q = rotate(g.linear(y, b + ".self_attn.q_proj", False), heads)
        k = rotate(g.linear(y, b + ".self_attn.k_proj", False), kv)
        v = g.linear(y, b + ".self_attn.v_proj", False)
        attended = g.attention(q, k, v, heads, kv, dim, causal)
        x = g.add(x, g.cast(g.linear(attended, b + ".self_attn.o_proj", False), trt.float32))
        audio_y = g.mlp(
            g.low(g.rms(x, b + ".audio_post_attention_layernorm", c["rms_norm_eps"])),
            b + ".audio_mlp",
        )
        text_y = g.mlp(
            g.low(g.rms(x, b + ".post_attention_layernorm", c["rms_norm_eps"])), b + ".mlp"
        )
        x = g.add(x, g.cast(select(audio_y, text_y), trt.float32))
        if debug:
            g.output(x, f"decoder_layer_{i}")
    x = g.rms(x, p + ".norm", c["rms_norm_eps"])
    if debug:
        g.output(x, "decoder_hidden")
    x = g.low(g.n.add_gather(x, last, 1).get_output(0))
    logits = g.cast(g.linear(x, "audio_lm_head", False), trt.float32)
    g.output(g.reshape(logits, (1, channels, vocab)), "logits")


def compile_engine(
    weights, config, capacity=512, debug=False, verbose=False, dtype=trt.float32, quant=None
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(options)
    decoder(Graph(network, weights, dtype, quant), config, capacity, debug)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("higgs_audio_v2 decoder TensorRT build failed")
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
    channels = config["num_codebooks"]
    profile.set_shape("audio_codes", (1, channels, 1), (1, channels, 32), (1, channels, 128))
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("higgs_audio_v2 codec TensorRT build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("higgs_audio_v2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("higgs_audio_v2 does not support max_prefill_tokens")
    if (
        request.task != "audio_generation"
        or request.precision not in DECODER_DTYPES
        or request.backend != "trt"
    ):
        raise ValueError("higgs_audio_v2 requires fp16 or fp32 audio_generation with backend=trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("higgs_audio_v2 supports one utterance without parallel sharding")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"higgs_audio_v2 quantization must be none or fp8, not {quantization!r}")
    if quantization != "none" and request.precision != "fp16":
        raise ValueError("higgs_audio_v2 FP8 quantization requires fp16 precision")
    if request.fp32_layers or request.mtp_seq_len is not None:
        raise NotImplementedError("higgs_audio_v2 does not support precision overrides or MTP")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("higgs_audio_v2 has no image or video profile")
    if request.max_sequence_length not in (None, 512):
        raise ValueError("higgs_audio_v2 requires a 512-token text and audio profile")
    from transformers import HiggsAudioV2Config, HiggsAudioV2TokenizerConfig, AutoTokenizer

    root = Path(request.model_dir)
    c = HiggsAudioV2Config.from_pretrained(root, local_files_only=True).to_dict()
    if (
        c["model_type"] != "higgs_audio_v2"
        or c["num_codebooks"] != 8
        or c["codebook_size"] != 1026
        or c["hidden_size"] != 3072
        or c["head_dim"] != 128
        or c["num_hidden_layers"] != 28
        or c["audio_token_id"] != 128016
        or c["audio_delay_token_id"] != 128014
        or c["audio_bos_token_id"] != 128013
        or c["audio_stream_bos_id"] != 1024
        or c["audio_stream_eos_id"] != 1025
        or c["hidden_act"] != "silu"
        or c["attention_bias"]
        or c["mlp_bias"]
        or c["rope_parameters"]["rope_type"] != "llama3"
    ):
        raise ValueError("higgs_audio_v2 unsupported dual-FFN topology")
    processor = json.loads((root / "processor_config.json").read_text())
    if processor["audio_tokenizer"] != dict(
        audio_tokenizer_class="HiggsAudioV2TokenizerModel",
        audio_tokenizer_name_or_path="bosonai/higgs-audio-v2-tokenizer",
    ):
        raise ValueError("higgs_audio_v2 requires the published audio tokenizer component")
    codec_root = root / "audio_tokenizer"
    codec = HiggsAudioV2TokenizerConfig.from_pretrained(codec_root, local_files_only=True)
    if (
        codec.num_quantizers != 8
        or codec.sample_rate != 24000
        or codec.codebook_size != 1024
        or codec.codebook_dim != 64
        or codec.hop_length != 960
        or codec.acoustic_model_config.upsampling_ratios != [8, 5, 4, 2, 3]
    ):
        raise ValueError("higgs_audio_v2 unsupported acoustic decoder topology")
    cc = dict(
        num_codebooks=codec.num_quantizers,
        codebook_dim=codec.codebook_dim,
        hidden_size=codec.acoustic_model_config.hidden_size,
        upsampling_ratios=codec.acoustic_model_config.upsampling_ratios,
    )
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    tokenizer_json = tokenizer.backend_tokenizer.to_str()
    description = json.loads(tokenizer_json)
    model = description["model"]
    if (
        description.get("normalizer") is not None
        or model.get("type") != "BPE"
        or model.get("unk_token") is not None
        or model.get("byte_fallback") is not False
        or model.get("ignore_merges") is not True
    ):
        raise ValueError("higgs_audio_v2 requires the published BPE options")
    pre = description["pre_tokenizer"]
    stages = pre["pretokenizers"]
    if (
        pre.get("type") != "Sequence"
        or len(stages) != 2
        or stages[0].get("type") != "Split"
        or stages[0].get("behavior") != "Isolated"
        or stages[0].get("invert") is not False
        or stages[1].get("type") != "ByteLevel"
        or stages[1].get("add_prefix_space") is not False
        or stages[1].get("use_regex") is not False
    ):
        raise ValueError("higgs_audio_v2 requires an isolated split followed by ByteLevel")
    probe = tokenizer.apply_chat_template(
        [
            dict(role="system", content="Generate audio following instruction."),
            dict(role="user", content="PROFILE_PROMPT"),
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    expected = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "Generate audio following instruction.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        "PROFILE_PROMPT<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n<|audio_out_bos|>"
    )
    if probe != expected:
        raise ValueError("higgs_audio_v2 unsupported chat template")
    writer.set_header(family="higgs_audio_v2", task=request.task, backend=request.backend)
    weights = load_file(str(root / "model.safetensors"))
    quant = None
    if quantization != "none":
        from .quantization import decoder_quantization

        packed = sorted(name for name, value in weights.items() if value.dtype.itemsize == 1)
        if packed:
            raise ValueError(
                "higgs_audio_v2 checkpoint is already quantized; self-quantization needs the "
                f"original BF16 checkpoint (found {packed[0]})"
            )
        quant = decoder_quantization(c, weights["model.norm.weight"], quantization)
    writer.add_bytes(
        "decoder.plan",
        compile_engine(
            weights,
            c,
            verbose=request.verbose,
            dtype=DECODER_DTYPES[request.precision],
            quant=quant,
        ),
    )
    del weights, quant
    writer.add_bytes(
        "codec.plan",
        compile_codec(load_file(str(codec_root / "model.safetensors")), cc, request.verbose),
    )
    writer.add_bytes("tokenizer.json", tokenizer_json.encode())
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            capacity=512,
            channels=8,
            vocab_size=1026,
            sample_rate=24000,
            hop_length=960,
            max_new_tokens=128,
            audio_token_id=128016,
            audio_delay_token_id=128014,
            audio_bos_token_id=128013,
            audio_stream_bos_id=1024,
            audio_stream_eos_id=1025,
        ),
    )
