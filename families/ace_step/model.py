# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the native ACE-Step v1.5 XL Turbo caption-to-music bundle."""

import json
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
    "_class_name": "AceStepTransformer1DModel",
    "is_turbo": True,
    "patch_size": 2,
    "in_channels": 192,
    "audio_acoustic_hidden_dim": 64,
    "encoder_hidden_size": 2048,
    "hidden_size": 2560,
    "num_hidden_layers": 32,
    "layer_types": ["sliding_attention", "full_attention"] * 16,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rope_theta": 1000000,
    "rms_norm_eps": 1e-6,
    "sliding_window": 128,
    "attention_bias": False,
    "intermediate_size": 9728,
}
_CONDITION_CONFIG = {
    "_class_name": "AceStepConditionEncoder",
    "hidden_size": 2048,
    "text_hidden_dim": 1024,
    "timbre_hidden_dim": 64,
    "intermediate_size": 6144,
    "num_lyric_encoder_hidden_layers": 8,
    "num_timbre_encoder_hidden_layers": 4,
    "layer_types": None,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "sliding_window": 128,
    "rope_theta": 1000000,
    "rms_norm_eps": 1e-6,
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
_SCHEDULER_CONFIG = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "invert_sigmas": False,
    "num_train_timesteps": 1,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "use_beta_sigmas": False,
    "use_dynamic_shifting": False,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}
_EMPTY_LYRIC = "# Languages\nen\n\n# Lyric\n<|endoftext|>"


def _reject_duplicate_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate ACE-Step config key: {key}")
        result[key] = value
    return result


def _validate_snapshot(root: Path) -> None:
    if describe(load_model_metadata(root)) is None:
        raise ValueError("expected the ACE-Step v1.5 XL Turbo Diffusers checkpoint")
    configs = {
        "text_encoder/config.json": _TEXT_CONFIG,
        "transformer/config.json": _DIT_CONFIG,
        "condition_encoder/config.json": _CONDITION_CONFIG,
        "vae/config.json": _VAE_CONFIG,
        "scheduler/scheduler_config.json": _SCHEDULER_CONFIG,
    }
    for file, expected in configs.items():
        actual = json.loads(
            (root / file).read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
        if file == "text_encoder/config.json":
            rope = actual.get("rope_parameters")
            if rope is not None and (
                not isinstance(rope, dict)
                or rope.keys() != {"rope_type", "rope_theta"}
                or rope["rope_type"] != "default"
                or type(rope["rope_theta"]) not in (int, float)
                or rope["rope_theta"] != _TEXT_CONFIG["rope_theta"]
            ):
                raise ValueError(f"unsupported ACE-Step checkpoint setting {file}:rope_parameters")
            actual = {**_TEXT_DEFAULTS, **actual}
            expected = {**_TEXT_DEFAULTS, **expected}
        for name, value in expected.items():
            if name not in actual or type(actual[name]) is not type(value) or actual[name] != value:
                raise ValueError(f"unsupported ACE-Step checkpoint setting {file}:{name}")


def build(request, writer) -> None:
    """Serialize conditioner, one Euler step, and the stereo VAE decoder."""
    if (request.task, request.backend, request.precision) != ("text_to_audio", "trt", "bf16"):
        raise ValueError("ACE-Step XL Turbo requires text_to_audio, trt, and bf16")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("ACE-Step XL Turbo supports single-device, single-request execution")
    if request.max_sequence_length not in (None, 256):
        raise ValueError("ACE-Step XL Turbo uses a 256-token caption profile")
    if request.quantization not in (None, "none", "fp8") or request.fp32_layers:
        raise ValueError(
            "ACE-Step XL Turbo supports quantization fp8 or none, no per-layer precision"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("ace_step does not support dynamic_kv_cache")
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
        raise ValueError("unsupported ACE-Step XL Turbo build option")

    root = Path(request.model_dir)
    _validate_snapshot(root)
    from tokenizers import Tokenizer

    from .engines import build_conditioner, build_decoder, build_flow
    from .quantization import flow_fp8_scales

    tokenizer_path = root / "tokenizer/tokenizer.json"
    tokenizer_text = tokenizer_path.read_text(encoding="utf-8")
    layout = json.loads(tokenizer_text, object_pairs_hook=_reject_duplicate_keys)
    validate_layout(layout)
    tokenizer = Tokenizer.from_str(tokenizer_text)
    lyrics = tokenizer.encode(_EMPTY_LYRIC).ids
    pad = tokenizer.token_to_id("<|endoftext|>")
    if len(lyrics) != 11 or pad != 151643 or tokenizer.get_vocab_size() != 151669:
        raise ValueError("ACE-Step tokenizer does not match the native text profile")
    # read_weights accepts only BF16 tensors, so an already quantized checkpoint is refused.
    fp8_scales = flow_fp8_scales(request.quantization)
    writer.set_header(family="ace_step", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer_text.encode("utf-8"))
    with writer.open_section("conditioner.plan") as section:
        build_conditioner(root, section, lyrics, request.verbose)
    with writer.open_section("flow.plan") as section:
        build_flow(root, section, len(lyrics), request.verbose, fp8_scales)
    with writer.open_section("decoder.plan") as section:
        build_decoder(root, section, request.verbose)
