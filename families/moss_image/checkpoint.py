# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and read the MOSS-Image checkpoint components."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .chat_template import CANONICAL_USER_CHAT_TEMPLATE, QWEN3_5_CHAT_TEMPLATE

IMAGE_SIZE = 1024
LATENT_SIZE = 64
LATENT_CHANNELS = 128
VAE_LATENT_CHANNELS = 32
VAE_LATENT_SIZE = 128
MAX_TEXT_LENGTH = 512
TEXT_CHUNK_SIZE = 64
TEXT_WIDTH = 4096
TEXT_VOCAB_SIZE = 248320
TEXT_LAYERS = 32
TEXT_LINEAR_LAYERS = 24
TEXT_FULL_LAYERS = 8
TEXT_NUM_HEADS = 16
TEXT_NUM_KV_HEADS = 4
TEXT_HEAD_DIM = 256
TEXT_ROTARY_DIM = 64
TEXT_ROPE_THETA = 10000000.0
TEXT_MLP_DIM = 12288
TEXT_RMS_EPS = 1e-6
TEXT_GDN_KEY_HEADS = 16
TEXT_GDN_VALUE_HEADS = 32
TEXT_GDN_HEAD_DIM = 128
TEXT_GDN_CONV_KERNEL = 4
TEXT_GDN_CONV_DIM = (
    TEXT_GDN_KEY_HEADS * TEXT_GDN_HEAD_DIM * 2 + TEXT_GDN_VALUE_HEADS * TEXT_GDN_HEAD_DIM
)
TEXT_GDN_VALUE_DIM = TEXT_GDN_VALUE_HEADS * TEXT_GDN_HEAD_DIM

DIT_DIM = 3072
DIT_FFN_DIM = 8192
DIT_NUM_HEADS = 24
DIT_HEAD_DIM = 128
DIT_NUM_LAYERS = 42
DIT_FREQ_DIM = 256
DIT_ROPE_BASE = 10000.0
DIT_RMS_EPS = 1e-6
DIT_DEFAULT_SKIP_LAYER = 22

VAE_BN_EPS = 1e-4
VAE_GROUPS = 32
VAE_NORM_EPS = 1e-6
VAE_DECODER_CHANNELS = (384, 384, 192, 96)

TEXT_LAYER_TYPES = [
    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(TEXT_LAYERS)
]

TEXT_CONFIG = {
    "model_type": "qwen3_5_text",
    "vocab_size": TEXT_VOCAB_SIZE,
    "hidden_size": TEXT_WIDTH,
    "intermediate_size": TEXT_MLP_DIM,
    "num_hidden_layers": TEXT_LAYERS,
    "num_attention_heads": TEXT_NUM_HEADS,
    "num_key_value_heads": TEXT_NUM_KV_HEADS,
    "head_dim": TEXT_HEAD_DIM,
    "hidden_act": "silu",
    "attention_bias": False,
    "attn_output_gate": True,
    "rms_norm_eps": TEXT_RMS_EPS,
    "partial_rotary_factor": 0.25,
    "full_attention_interval": 4,
    "layer_types": TEXT_LAYER_TYPES,
    "linear_conv_kernel_dim": TEXT_GDN_CONV_KERNEL,
    "linear_key_head_dim": TEXT_GDN_HEAD_DIM,
    "linear_num_key_heads": TEXT_GDN_KEY_HEADS,
    "linear_num_value_heads": TEXT_GDN_VALUE_HEADS,
    "linear_value_head_dim": TEXT_GDN_HEAD_DIM,
}

TEXT_ROPE_PARAMETERS = {
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
    "rope_type": "default",
}

DIT_CONFIG = {
    "_class_name": "MOSSImageTransformer",
    "dim": DIT_DIM,
    "ffn_dim": DIT_FFN_DIM,
    "freq_dim": DIT_FREQ_DIM,
    "latent_channels": LATENT_CHANNELS,
    "num_heads": DIT_NUM_HEADS,
    "num_layers": DIT_NUM_LAYERS,
    "rope_base": DIT_ROPE_BASE,
    "text_dim": TEXT_WIDTH,
}

VAE_CONFIG = {
    "_class_name": "AutoencoderKLFlux2",
    "act_fn": "silu",
    "batch_norm_eps": VAE_BN_EPS,
    "decoder_block_out_channels": [96, 192, 384, 384],
    "in_channels": 3,
    "latent_channels": VAE_LATENT_CHANNELS,
    "layers_per_block": 2,
    "mid_block_add_attention": True,
    "norm_num_groups": VAE_GROUPS,
    "out_channels": 3,
    "patch_size": [2, 2],
    "sample_size": IMAGE_SIZE,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "use_post_quant_conv": True,
}

SCHEDULER_CONFIG = {
    "_class_name": "MOSSImageScheduler",
    "num_train_timesteps": 1000,
    "shift": 5.0,
    "training_shift": 1.0,
}

_SCHEDULER_DEFAULTS = {
    "use_dynamic_shifting": False,
    "use_karras_sigmas": False,
    "use_exponential_sigmas": False,
    "use_beta_sigmas": False,
    "invert_sigmas": False,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
}

QWEN3_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON field {key!r}")
        fields[key] = value
    return fields


def _matches(value, expected):
    if (
        isinstance(expected, float)
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    ):
        return float(value) == expected
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _matches(value[key], item) for key, item in expected.items()
        )
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _matches(a, b) for a, b in zip(value, expected, strict=True)
        )
    return value == expected


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"JSON contains nonstandard numeric literal: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"JSON float overflows IEEE-754 double: {token}")
    return value


def _check_utf8_scalars(value: object) -> None:
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("JSON string contains lone UTF-16 surrogate") from exc
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_utf8_scalars(key)
            _check_utf8_scalars(item)
    elif isinstance(value, list):
        for item in value:
            _check_utf8_scalars(item)


def _load_strict_json(raw: str) -> object:
    parsed = json.loads(
        raw,
        object_pairs_hook=_unique_fields,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_float,
    )
    _check_utf8_scalars(parsed)
    return parsed


def read_config(path: Path, expected: dict) -> dict:
    data = _load_strict_json(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    for field, value in expected.items():
        if field not in data or not _matches(data[field], value):
            raise ValueError(f"{path.parent.name}/{path.name}: expected {field} = {value!r}")
    return data


def validate_text_encoder(path: Path) -> None:
    top = read_config(path, {"model_type": "qwen3_5", "architectures": ["Qwen3_5Model"]})
    text_cfg = top.get("text_config")
    if not isinstance(text_cfg, dict):
        raise ValueError("text_encoder/config.json: missing text_config object")
    for field, value in TEXT_CONFIG.items():
        if field not in text_cfg or not _matches(text_cfg[field], value):
            raise ValueError(f"text_encoder/config.json text_config.{field}: expected {value!r}")
    rope = text_cfg.get("rope_parameters")
    if not isinstance(rope, dict):
        raise ValueError("text_encoder/config.json: missing text_config.rope_parameters")
    for field, value in TEXT_ROPE_PARAMETERS.items():
        if field not in rope or not _matches(rope[field], value):
            raise ValueError(
                f"text_encoder/config.json text_config.rope_parameters.{field}: expected {value!r}"
            )
    if text_cfg.get("mamba_ssm_dtype", "float32") != "float32":
        raise ValueError("text_encoder/config.json: expected float32 mamba_ssm_dtype")


def validate_scheduler(path: Path) -> None:
    data = read_config(path, SCHEDULER_CONFIG)
    for field, value in _SCHEDULER_DEFAULTS.items():
        if field in data and not _matches(data[field], value):
            raise ValueError(f"unsupported MOSS-Image scheduler option {field!r}")


def _byte_level_symbols() -> frozenset[str]:
    # Standard GPT-2 ByteLevel BPE 256-byte bijection (MIT; see NOTICE).
    printable = (*range(33, 127), *range(161, 173), *range(174, 256))
    remapped = tuple(256 + idx for idx in range(256 - len(printable)))
    return frozenset(chr(code) for code in (*printable, *remapped))


_BYTE_LEVEL_SYMBOLS = _byte_level_symbols()
MAX_ADDED_TOKEN_BYTES = 64
MAX_TOKENIZER_BYTES = 64 * 1024 * 1024
_ALLOWED_CHAT_TEMPLATES = frozenset(
    tpl.replace("\r\n", "\n").strip()
    for tpl in (QWEN3_5_CHAT_TEMPLATE, CANONICAL_USER_CHAT_TEMPLATE)
)


def _validate_chat_template(template: str) -> None:
    if template.replace("\r\n", "\n").strip() not in _ALLOWED_CHAT_TEMPLATES:
        raise ValueError("unsupported MOSS-Image chat_template")


def _validate_tokenizer_config(tokenizer_dir: Path) -> None:
    cfg_path = tokenizer_dir / "tokenizer_config.json"
    if not cfg_path.is_file():
        raise ValueError("tokenizer/tokenizer_config.json is required")
    cfg = _load_strict_json(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("tokenizer/tokenizer_config.json must contain a JSON object")
    if "truncation_side" in cfg and cfg["truncation_side"] != "right":
        raise ValueError(f"unsupported MOSS-Image truncation_side: {cfg['truncation_side']!r}")
    if "add_prefix_space" in cfg and cfg["add_prefix_space"] is not False:
        raise ValueError("unsupported MOSS-Image tokenizer add_prefix_space")
    if "split_special_tokens" in cfg and cfg["split_special_tokens"] is not False:
        raise ValueError("unsupported MOSS-Image tokenizer split_special_tokens")
    if cfg.get("bos_token") is not None:
        raise ValueError("unsupported MOSS-Image tokenizer bos_token")

    template_path = tokenizer_dir / "chat_template.jinja"
    if template_path.is_file():
        template = template_path.read_text(encoding="utf-8")
    elif isinstance(cfg.get("chat_template"), str):
        template = cfg["chat_template"]
    else:
        raise ValueError("MOSS-Image tokenizer requires chat_template.jinja or chat_template")
    _validate_chat_template(template)


def validate_tokenizer(tokenizer_dir: Path) -> bytes:
    path = tokenizer_dir / "tokenizer.json"
    with path.open("rb") as handle:
        raw = handle.read(MAX_TOKENIZER_BYTES + 1)
    if len(raw) > MAX_TOKENIZER_BYTES:
        raise ValueError(f"tokenizer/tokenizer.json exceeds {MAX_TOKENIZER_BYTES} byte limit")
    if b"\x00" in raw:
        raise ValueError("tokenizer/tokenizer.json contains raw NUL byte")
    data = _load_strict_json(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("tokenizer/tokenizer.json must contain a JSON object")
    if "version" in data and data["version"] != "1.0":
        raise ValueError(f"unsupported MOSS-Image tokenizer version: {data['version']!r}")
    norm = data.get("normalizer")
    if norm is not None and not (isinstance(norm, dict) and norm.get("type") == "NFC"):
        raise ValueError("unsupported MOSS-Image tokenizer normalizer")
    for field in ("truncation", "padding"):
        if data.get(field) is not None:
            raise ValueError(f"unsupported MOSS-Image tokenizer {field}")

    def _is_byte_level_obj(obj: object) -> bool:
        return (
            isinstance(obj, dict)
            and obj.get("type") == "ByteLevel"
            and isinstance(obj.get("add_prefix_space"), bool)
            and isinstance(obj.get("trim_offsets"), bool)
            and isinstance(obj.get("use_regex"), bool)
        )

    post = data.get("post_processor")
    if post is not None and not _is_byte_level_obj(post):
        raise ValueError("unsupported MOSS-Image tokenizer post_processor")
    decoder = data.get("decoder")
    if not _is_byte_level_obj(decoder):
        raise ValueError("unsupported MOSS-Image tokenizer decoder")
    pre = data.get("pre_tokenizer")
    steps = (
        pre.get("pretokenizers")
        if isinstance(pre, dict) and pre.get("type") == "Sequence"
        else None
    )
    if (
        not isinstance(steps, list)
        or len(steps) != 2
        or not isinstance(steps[0], dict)
        or not _is_byte_level_obj(steps[1])
        or steps[0].get("type") != "Split"
        or not isinstance(steps[0].get("pattern"), dict)
        or steps[0]["pattern"].get("Regex") != QWEN3_SPLIT_REGEX
        or steps[0].get("behavior") != "Isolated"
        or steps[0].get("invert") is not False
        or steps[1].get("add_prefix_space") is not False
        or steps[1].get("use_regex") is not False
    ):
        raise ValueError("unsupported MOSS-Image tokenizer pre_tokenizer layout")
    model = data.get("model")
    if not isinstance(model, dict) or model.get("type", "BPE") != "BPE":
        raise ValueError("unsupported MOSS-Image tokenizer model type")
    if (
        model.get("byte_fallback", False) is not False
        or model.get("ignore_merges", False) is not False
        or model.get("dropout") is not None
        or model.get("unk_token") is not None
        or model.get("continuing_subword_prefix") not in (None, "")
        or model.get("end_of_word_suffix") not in (None, "")
    ):
        raise ValueError("unsupported MOSS-Image tokenizer BPE settings")
    vocab = model.get("vocab")
    merges = model.get("merges")
    if not isinstance(vocab, dict) or not vocab or not isinstance(merges, list):
        raise ValueError("MOSS-Image tokenizer.json requires non-empty vocab and merges")
    base_vocab_size = len(vocab)
    if base_vocab_size > TEXT_VOCAB_SIZE:
        raise ValueError(f"MOSS-Image vocab exceeds TEXT_VOCAB_SIZE: {base_vocab_size}")
    base_id_to_piece: dict[int, str] = {}
    for piece, token_id in vocab.items():
        if not isinstance(piece, str) or not piece:
            raise ValueError("MOSS-Image tokenizer.json vocab keys must be non-empty strings")
        if type(token_id) is not int or not (0 <= token_id < base_vocab_size):
            raise ValueError(
                f"MOSS-Image vocab id out of contiguous range [0, {base_vocab_size}): {token_id!r}"
            )
        if token_id in base_id_to_piece:
            raise ValueError(f"MOSS-Image duplicate vocab id: {token_id}")
        base_id_to_piece[token_id] = piece
    missing_bytes = _BYTE_LEVEL_SYMBOLS - vocab.keys()
    if missing_bytes:
        raise ValueError(
            f"MOSS-Image tokenizer.json vocab missing {len(missing_bytes)} ByteLevel byte symbols"
        )
    merge_kind: str | None = None
    for entry in merges:
        if isinstance(entry, str):
            if entry.startswith("#version"):
                continue
            if merge_kind is None:
                merge_kind = "str"
            elif merge_kind != "str":
                raise ValueError("MOSS-Image tokenizer.json mixes string and pair merge entries")
            parts = entry.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"MOSS-Image invalid string merge entry: {entry!r}")
            first, second = parts
        elif (
            isinstance(entry, list)
            and len(entry) == 2
            and isinstance(entry[0], str)
            and isinstance(entry[1], str)
            and entry[0]
            and entry[1]
        ):
            if merge_kind is None:
                merge_kind = "pair"
            elif merge_kind != "pair":
                raise ValueError("MOSS-Image tokenizer.json mixes string and pair merge entries")
            first, second = entry
        else:
            raise ValueError(f"MOSS-Image invalid merge entry: {entry!r}")
        if first not in vocab or second not in vocab or (first + second) not in vocab:
            raise ValueError(f"MOSS-Image merge references unknown token: {first!r}, {second!r}")

    added = data.get("added_tokens", [])
    if not isinstance(added, list):
        raise ValueError("MOSS-Image tokenizer.json added_tokens must be a list")
    added_contents: set[str] = set()
    added_ids: set[int] = set()
    expected_next_added_id = base_vocab_size
    for item in added:
        if not isinstance(item, dict) or not isinstance(item.get("content"), str):
            raise ValueError("invalid MOSS-Image added_tokens entry")
        if not isinstance(item.get("special"), bool):
            raise ValueError("MOSS-Image added_tokens entry requires boolean 'special'")
        content = item["content"]
        token_id = item.get("id")
        if (
            not content
            or len(content.encode("utf-8")) > MAX_ADDED_TOKEN_BYTES
            or type(token_id) is not int
            or not (0 <= token_id < TEXT_VOCAB_SIZE)
        ):
            raise ValueError(f"MOSS-Image added token out of range: {item!r}")
        for flag in ("lstrip", "rstrip", "single_word", "normalized"):
            if item.get(flag) is not False:
                raise ValueError(f"unsupported MOSS-Image added token option {flag!r}")
        if content in added_contents or token_id in added_ids:
            raise ValueError(f"MOSS-Image duplicate added token: {content!r} ({token_id})")
        if content in vocab and vocab[content] != token_id:
            raise ValueError(f"MOSS-Image added token content collides with vocab: {content!r}")
        if token_id in base_id_to_piece and base_id_to_piece[token_id] != content:
            raise ValueError(f"MOSS-Image added token id collides with vocab: {token_id}")
        if content not in vocab:
            if token_id != expected_next_added_id:
                raise ValueError(
                    "MOSS-Image new added_tokens IDs must be strictly ascending and contiguous"
                    f" from base vocab size: expected {expected_next_added_id}, got {token_id}"
                )
            expected_next_added_id += 1
        added_contents.add(content)
        added_ids.add(token_id)
    for required in ("<|im_start|>", "<|im_end|>", "<think>"):
        if required not in added_contents:
            raise ValueError(f"MOSS-Image tokenizer.json missing literal added_token {required!r}")
    _validate_tokenizer_config(tokenizer_dir)
    return raw


def validate_vae_bn_stats(bn_mean, bn_var):
    import numpy as np

    mean_f32 = np.asarray(bn_mean, dtype=np.float32)
    var_f32 = np.asarray(bn_var, dtype=np.float32)
    if not np.isfinite(mean_f32).all():
        raise ValueError("MOSS-Image VAE bn.running_mean contains nonfinite values")
    if not np.isfinite(var_f32).all() or bool((var_f32 < 0.0).any()):
        raise ValueError("MOSS-Image VAE bn.running_var must be finite and non-negative")
    bn_std = np.sqrt(var_f32 + np.float32(VAE_BN_EPS))
    if not np.isfinite(bn_std).all():
        raise ValueError("MOSS-Image VAE derived bn_std contains nonfinite values")
    return bn_std


def validate_snapshot(root: Path) -> bytes:
    index = read_config(
        root / "model_index.json",
        {
            "_class_name": "MOSSImagePipeline",
            "scheduler": ["pipeline_moss_image", "MOSSImageScheduler"],
            "text_encoder": ["transformers", "Qwen3_5Model"],
            "transformer": ["pipeline_moss_image", "MOSSImageTransformer"],
            "vae": ["diffusers", "AutoencoderKLFlux2"],
        },
    )
    if index.get("tokenizer") not in (
        ["transformers", "Qwen2Tokenizer"],
        ["transformers", "Qwen2TokenizerFast"],
    ):
        raise ValueError("expected the MOSS-Image Qwen2 tokenizer")
    validate_text_encoder(root / "text_encoder" / "config.json")
    read_config(root / "transformer" / "config.json", DIT_CONFIG)
    read_config(root / "vae" / "config.json", VAE_CONFIG)
    validate_scheduler(root / "scheduler" / "scheduler_config.json")
    return validate_tokenizer(root / "tokenizer")


def _component_shards(
    component_dir: Path, component: str
) -> tuple[tuple[str, ...], dict[str, str] | None]:
    if component == "text_encoder":
        index_name = "model.safetensors.index.json"
        single_name = "model.safetensors"
    else:
        index_name = "diffusion_pytorch_model.safetensors.index.json"
        single_name = "diffusion_pytorch_model.safetensors"
    index_path = component_dir / index_name
    if index_path.is_file():
        data = _load_strict_json(index_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{component}/{index_name} must contain a JSON object")
        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"{component}/{index_name}: missing weight_map")
        declared: dict[str, str] = {}
        for tensor_name, shard_name in weight_map.items():
            if type(tensor_name) is not str or not tensor_name:
                raise ValueError(f"{component}/{index_name}: invalid tensor key {tensor_name!r}")
            if type(shard_name) is not str:
                raise ValueError(
                    f"{component}/{index_name}: shard name for {tensor_name!r} must be a string"
                )
            if Path(shard_name).name != shard_name or shard_name in ("", ".", ".."):
                raise ValueError(f"{component}: invalid shard path {shard_name!r}")
            declared[tensor_name] = shard_name
        shards = tuple(sorted(set(declared.values())))
        for shard in shards:
            if not (component_dir / shard).is_file():
                raise ValueError(f"{component}: missing shard file {shard!r}")
        return shards, declared
    single_path = component_dir / single_name
    if single_path.is_file():
        return (single_name,), None
    raise FileNotFoundError(f"no safetensors checkpoint found in {component_dir}")


class ComponentWeights:
    """Read checkpoint tensors on demand with exact dtype and shape validation."""

    def __init__(self, stack, root: Path, component: str):
        from safetensors import safe_open

        component_dir = root / component
        self.dtype = "F32" if component == "vae" else "BF16"
        self.files = {}
        shards, declared = _component_shards(component_dir, component)
        handles = {}
        shard_keys = {}
        for name in shards:
            handle = stack.enter_context(safe_open(component_dir / name, framework="pt"))
            handles[name] = handle
            keys = set(handle.keys())
            shard_keys[name] = keys
            if declared is None:
                for key in keys:
                    if key in self.files:
                        raise ValueError(f"duplicate {component} weight {key!r}")
                    self.files[key] = handle
        if declared is not None:
            for key, shard in declared.items():
                if key not in shard_keys[shard]:
                    raise ValueError(
                        f"{component}: weight_map maps {key!r} to {shard!r}, "
                        "but the tensor is absent from that shard"
                    )
                self.files[key] = handles[shard]

    def get(self, name: str, shape: tuple[int, ...], *, expected_dtype: str | None = None):
        if name not in self.files:
            raise ValueError(f"missing checkpoint weight {name!r}")
        dtype = self.dtype if expected_dtype is None else expected_dtype
        handle = self.files[name]
        metadata = handle.get_slice(name)
        if metadata.get_dtype() != dtype or tuple(metadata.get_shape()) != tuple(shape):
            raise ValueError(
                f"{name}: expected {dtype} tensor shaped {tuple(shape)}, "
                f"got {metadata.get_dtype()} {tuple(metadata.get_shape())}"
            )
        value = handle.get_tensor(name)
        if dtype == "BF16":
            import ml_dtypes
            import torch

            return value.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return value.numpy()
