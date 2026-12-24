# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the native ACE-Step 1.5 caption-to-music bundle."""

import json
import math
import struct
from pathlib import Path

from tensorrt_model_connect.model_support import load_model_metadata

from .support import describe
from .tokenizer_layout import validate_layout

_TEXT_CONFIG = {
    "model_type": "qwen3",
    "hidden_size": 1024,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 3072,
    "rope_theta": 1000000,
    "rms_norm_eps": 1e-6,
    "vocab_size": 151669,
    "attention_bias": False,
}
_TEXT_DEFAULTS = {
    "hidden_act": "silu",
    "rope_scaling": None,
    "use_sliding_window": False,
    "max_window_layers": 28,
    "layer_types": ["full_attention"] * 28,
}
_DIT_CONFIG = {
    "architectures": ["AceStepConditionGenerationModel"],
    "model_type": "acestep",
    "model_version": "turbo",
    "is_turbo": True,
    "patch_size": 2,
    "in_channels": 192,
    "audio_acoustic_hidden_dim": 64,
    "text_hidden_dim": 1024,
    "timbre_hidden_dim": 64,
    "timbre_fix_frame": 750,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_hidden_layers": 24,
    "num_lyric_encoder_hidden_layers": 8,
    "num_timbre_encoder_hidden_layers": 4,
    "layer_types": ["sliding_attention", "full_attention"] * 12,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_act": "silu",
    "rope_theta": 1000000,
    "rope_scaling": None,
    "rms_norm_eps": 1e-6,
    "use_sliding_window": True,
    "sliding_window": 128,
    "attention_bias": False,
}
_VAE_CONFIG = {
    "_class_name": "AutoencoderOobleck",
    "audio_channels": 2,
    "decoder_channels": 128,
    "decoder_input_channels": 64,
    "downsampling_ratios": [2, 4, 4, 6, 10],
    "channel_multiples": [1, 2, 4, 8, 16],
    "sampling_rate": 48000,
}
_EMPTY_LYRIC = "# Languages\nen\n\n# Lyric\n<|endoftext|>"


def _reject_duplicate_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate ACE-Step 1.5 config key: {key}")
        result[key] = value
    return result


def _validate_rope_parameters(file: str, actual: dict, rope_theta: int) -> None:
    rope = actual.get("rope_parameters")
    if rope is not None and (
        not isinstance(rope, dict)
        or rope.keys() != {"rope_type", "rope_theta"}
        or rope["rope_type"] != "default"
        or type(rope["rope_theta"]) not in (int, float)
        or rope["rope_theta"] != rope_theta
    ):
        raise ValueError(f"unsupported ACE-Step 1.5 checkpoint setting {file}:rope_parameters")


def _strict_equal(actual, expected) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_equal(a, b) for a, b in zip(actual, expected)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _strict_equal(actual[k], expected[k]) for k in expected
        )
    return actual == expected


def _validate_snapshot(root: Path) -> None:
    if describe(load_model_metadata(root)) is None:
        raise ValueError("expected the ACE-Step 1.5 Turbo checkpoint")
    configs = {
        "config.json": _DIT_CONFIG,
        "acestep-v15-turbo/config.json": _DIT_CONFIG,
        "Qwen3-Embedding-0.6B/config.json": _TEXT_CONFIG,
        "vae/config.json": _VAE_CONFIG,
    }
    for file, expected in configs.items():
        actual = json.loads(
            (root / file).read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
        if file in ("config.json", "acestep-v15-turbo/config.json"):
            _validate_rope_parameters(file, actual, _DIT_CONFIG["rope_theta"])
        elif file == "Qwen3-Embedding-0.6B/config.json":
            _validate_rope_parameters(file, actual, _TEXT_CONFIG["rope_theta"])
            actual = {**_TEXT_DEFAULTS, **actual}
            expected = {**_TEXT_DEFAULTS, **expected}
        for name, value in expected.items():
            if name not in actual or not _strict_equal(actual[name], value):
                raise ValueError(f"unsupported ACE-Step 1.5 checkpoint setting {file}:{name}")


def _attn_shapes(prefix: str, hidden: int, heads: int, kv_heads: int) -> dict[str, tuple[int, ...]]:
    q_dim, kv_dim = heads * 128, kv_heads * 128
    return {
        f"{prefix}.q_proj.weight": (q_dim, hidden),
        f"{prefix}.k_proj.weight": (kv_dim, hidden),
        f"{prefix}.v_proj.weight": (kv_dim, hidden),
        f"{prefix}.o_proj.weight": (hidden, q_dim),
        f"{prefix}.q_norm.weight": (128,),
        f"{prefix}.k_norm.weight": (128,),
    }


def _mlp_shapes(prefix: str, hidden: int, intermediate: int) -> dict[str, tuple[int, ...]]:
    return {
        f"{prefix}.gate_proj.weight": (intermediate, hidden),
        f"{prefix}.up_proj.weight": (intermediate, hidden),
        f"{prefix}.down_proj.weight": (hidden, intermediate),
    }


def _encoder_shapes(
    prefix: str, layers: int, hidden: int, intermediate: int
) -> dict[str, tuple[int, ...]]:
    shapes = {f"{prefix}norm.weight": (hidden,)}
    for index in range(layers):
        layer = f"{prefix}layers.{index}"
        shapes[f"{layer}.input_layernorm.weight"] = (hidden,)
        shapes[f"{layer}.post_attention_layernorm.weight"] = (hidden,)
        shapes.update(_attn_shapes(f"{layer}.self_attn", hidden, 16, 8))
        shapes.update(_mlp_shapes(f"{layer}.mlp", hidden, intermediate))
    return shapes


def text_encoder_shapes() -> dict[str, tuple[int, ...]]:
    return {
        "embed_tokens.weight": (151669, 1024),
        **_encoder_shapes("", 28, 1024, 3072),
    }


def condition_encoder_shapes() -> dict[str, tuple[int, ...]]:
    return {
        "encoder.text_projector.weight": (2048, 1024),
        "encoder.lyric_encoder.embed_tokens.weight": (2048, 1024),
        "encoder.lyric_encoder.embed_tokens.bias": (2048,),
        **_encoder_shapes("encoder.lyric_encoder.", 8, 2048, 6144),
        "encoder.timbre_encoder.embed_tokens.weight": (2048, 64),
        "encoder.timbre_encoder.embed_tokens.bias": (2048,),
        **_encoder_shapes("encoder.timbre_encoder.", 4, 2048, 6144),
    }


def flow_shapes() -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "decoder.condition_embedder.weight": (2048, 2048),
        "decoder.condition_embedder.bias": (2048,),
        "decoder.proj_in.1.weight": (2048, 192, 2),
        "decoder.proj_in.1.bias": (2048,),
        "decoder.proj_out.1.weight": (2048, 64, 2),
        "decoder.proj_out.1.bias": (64,),
        "decoder.norm_out.weight": (2048,),
        "decoder.scale_shift_table": (1, 2, 2048),
    }
    for name in ("decoder.time_embed", "decoder.time_embed_r"):
        shapes[f"{name}.linear_1.weight"] = (2048, 256)
        shapes[f"{name}.linear_1.bias"] = (2048,)
        shapes[f"{name}.linear_2.weight"] = (2048, 2048)
        shapes[f"{name}.linear_2.bias"] = (2048,)
        shapes[f"{name}.time_proj.weight"] = (6 * 2048, 2048)
        shapes[f"{name}.time_proj.bias"] = (6 * 2048,)
    for index in range(24):
        layer = f"decoder.layers.{index}"
        shapes[f"{layer}.scale_shift_table"] = (1, 6, 2048)
        shapes[f"{layer}.self_attn_norm.weight"] = (2048,)
        shapes[f"{layer}.cross_attn_norm.weight"] = (2048,)
        shapes[f"{layer}.mlp_norm.weight"] = (2048,)
        shapes.update(_attn_shapes(f"{layer}.self_attn", 2048, 16, 8))
        shapes.update(_attn_shapes(f"{layer}.cross_attn", 2048, 16, 8))
        shapes.update(_mlp_shapes(f"{layer}.mlp", 2048, 6144))
    return shapes


def decoder_shapes() -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "decoder.conv1.weight_g": (2048, 1, 1),
        "decoder.conv1.weight_v": (2048, 64, 7),
        "decoder.conv1.bias": (2048,),
        "decoder.snake1.alpha": (1, 128, 1),
        "decoder.snake1.beta": (1, 128, 1),
        "decoder.conv2.weight_g": (2, 1, 1),
        "decoder.conv2.weight_v": (2, 128, 7),
    }
    channels = (2048, 1024, 512, 256, 128, 128)
    for index, stride in enumerate((10, 6, 4, 4, 2)):
        in_ch, out_ch = channels[index], channels[index + 1]
        block = f"decoder.block.{index}"
        shapes[f"{block}.snake1.alpha"] = (1, in_ch, 1)
        shapes[f"{block}.snake1.beta"] = (1, in_ch, 1)
        shapes[f"{block}.conv_t1.weight_g"] = (in_ch, 1, 1)
        shapes[f"{block}.conv_t1.weight_v"] = (in_ch, out_ch, 2 * stride)
        shapes[f"{block}.conv_t1.bias"] = (out_ch,)
        for stage in (1, 2, 3):
            res = f"{block}.res_unit{stage}"
            shapes[f"{res}.snake1.alpha"] = (1, out_ch, 1)
            shapes[f"{res}.snake1.beta"] = (1, out_ch, 1)
            shapes[f"{res}.conv1.weight_g"] = (out_ch, 1, 1)
            shapes[f"{res}.conv1.weight_v"] = (out_ch, out_ch, 7)
            shapes[f"{res}.conv1.bias"] = (out_ch,)
            shapes[f"{res}.snake2.alpha"] = (1, out_ch, 1)
            shapes[f"{res}.snake2.beta"] = (1, out_ch, 1)
            shapes[f"{res}.conv2.weight_g"] = (out_ch, 1, 1)
            shapes[f"{res}.conv2.weight_v"] = (out_ch, out_ch, 1)
            shapes[f"{res}.conv2.bias"] = (out_ch,)
    return shapes


_MAX_HEADER_BYTES = 100 * 1024 * 1024


def validate_weight_headers(path: Path, expected_shapes: dict[str, tuple[int, ...]]) -> None:
    size = path.stat().st_size
    if size < 8:
        raise ValueError(f"truncated ACE-Step 1.5 safetensors file: {path}")
    with path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        if header_len == 0 or header_len > _MAX_HEADER_BYTES or 8 + header_len > size:
            raise ValueError(f"invalid ACE-Step 1.5 safetensors header length in {path}")
        header = json.loads(
            handle.read(header_len).decode("utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
    if not isinstance(header, dict):
        raise ValueError(f"invalid ACE-Step 1.5 safetensors header in {path}")
    data_bytes = size - 8 - header_len
    for key, shape in expected_shapes.items():
        entry = header.get(key)
        if not isinstance(entry, dict):
            raise ValueError(f"missing ACE-Step 1.5 checkpoint tensor: {key}")
        if entry.get("dtype") != "BF16":
            raise ValueError(f"ACE-Step 1.5 checkpoint tensor {key} must be BF16")
        actual = entry.get("shape")
        if (
            not isinstance(actual, list)
            or any(type(dim) is not int for dim in actual)
            or tuple(actual) != shape
        ):
            raise ValueError(
                f"ACE-Step 1.5 checkpoint tensor {key} has shape {actual}, expected {shape}"
            )
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in offsets)
            or offsets[0] < 0
            or offsets[1] > data_bytes
            or offsets[1] - offsets[0] != math.prod(shape) * 2
        ):
            raise ValueError(f"ACE-Step 1.5 checkpoint tensor {key} has invalid data_offsets")


def validate_checkpoint_headers(root: Path) -> None:
    validate_weight_headers(root / "Qwen3-Embedding-0.6B/model.safetensors", text_encoder_shapes())
    validate_weight_headers(
        root / "acestep-v15-turbo/model.safetensors",
        {**condition_encoder_shapes(), **flow_shapes()},
    )
    validate_weight_headers(root / "vae/diffusion_pytorch_model.safetensors", decoder_shapes())


def build(request, writer) -> None:
    """Serialize conditioner, one Turbo Euler step, and the stereo VAE decoder."""
    if (request.task, request.backend, request.precision) != ("text_to_audio", "trt", "bf16"):
        raise ValueError("ACE-Step 1.5 requires text_to_audio, trt, and bf16")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("ACE-Step 1.5 supports single-device, single-request execution")
    if request.max_sequence_length not in (None, 256):
        raise ValueError("ACE-Step 1.5 uses a 256-token caption profile")
    if request.quantization not in (None, "none", "fp8") or request.fp32_layers:
        raise ValueError("ACE-Step 1.5 supports quantization fp8 or none, no per-layer precision")
    if request.dynamic_kv_cache:
        raise NotImplementedError("ace_step_1_5 does not support dynamic_kv_cache")
    if any(
        value is not None
        for value in (
            request.image_height,
            request.image_width,
            request.video_num_frames,
            request.mtp_seq_len,
            request.graph_transform,
        )
    ):
        raise ValueError("unsupported ACE-Step 1.5 build option")

    root = Path(request.model_dir)
    _validate_snapshot(root)
    from tokenizers import Tokenizer

    from .engines import build_conditioner, build_decoder, build_flow
    from .quantization import flow_fp8_scales

    tokenizer_path = root / "Qwen3-Embedding-0.6B/tokenizer.json"
    tokenizer_text = tokenizer_path.read_text(encoding="utf-8")
    if "\x00" in tokenizer_text:
        raise ValueError("ACE-Step 1.5 tokenizer.json contains an embedded NUL byte")
    layout = json.loads(tokenizer_text, object_pairs_hook=_reject_duplicate_keys)
    validate_layout(layout)
    tokenizer = Tokenizer.from_str(tokenizer_text)
    lyrics = tokenizer.encode(_EMPTY_LYRIC).ids
    pad = tokenizer.token_to_id("<|endoftext|>")
    if len(lyrics) != 11 or pad != 151643 or tokenizer.get_vocab_size() != 151669:
        raise ValueError("ACE-Step 1.5 tokenizer does not match the native text profile")
    validate_checkpoint_headers(root)
    # The header check above already requires a BF16 checkpoint (no FP8 weights).
    fp8_scales = flow_fp8_scales(request.quantization)
    writer.set_header(family="ace_step_1_5", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer_text.encode("utf-8"))
    with writer.open_section("conditioner.plan") as section:
        build_conditioner(root, section, lyrics, request.verbose)
    with writer.open_section("flow.plan") as section:
        build_flow(root, section, len(lyrics), request.verbose, fp8_scales)
    with writer.open_section("decoder.plan") as section:
        build_decoder(root, section, request.verbose)
