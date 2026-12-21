# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict checkpoint, preprocessor, and vocabulary validation for MGP-STR."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

A3_GROUPS = 8
CHAR_EOS_ID = 1
CHAR_EOS_TOKEN = "[s]"
BPE_VOCAB_SIZE = 50257
BPE_EOS_ID = 2
BPE_EOS_TOKEN = "#"
BPE_EOT_ID = 50256
BPE_EOT_TOKEN = "<|endoftext|>"
WP_VOCAB_SIZE = 30522
WP_EOS_ID = 102
WP_EOS_TOKEN = "[SEP]"

SUPPORTED_MODEL_TYPES = frozenset({"mgp-str", "mgp_str"})
SUPPORTED_ARCHITECTURES = frozenset({"MgpstrForSceneTextRecognition", "MGPSTRModel"})
SUPPORTED_PROCESSORS = frozenset({"ViTImageProcessor", "ViTFeatureExtractor"})
SUPPORTED_RESAMPLE = frozenset({2, 3})  # 2 = PIL bilinear, 3 = PIL bicubic

_MISSING = object()


@dataclass(frozen=True)
class PreprocessConfig:
    height: int
    width: int
    resample: int
    rescale_factor: float
    do_normalize: bool
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]


@dataclass(frozen=True)
class Vocabularies:
    char_tokens: tuple[str, ...]
    bpe_tokens: tuple[str, ...]
    wp_tokens: tuple[str, ...]


@dataclass(frozen=True)
class MgpstrBundleConfig:
    image_height: int
    image_width: int
    patch_height: int
    patch_width: int
    num_channels: int
    max_token_length: int
    num_character_labels: int
    num_bpe_labels: int
    num_wordpiece_labels: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    mlp_hidden_dim: int
    qkv_bias: bool
    layer_norm_eps: float
    preprocess: PreprocessConfig
    mlp_ratio: float = 4.0

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def grid_height(self) -> int:
        return self.image_height // self.patch_height

    @property
    def grid_width(self) -> int:
        return self.image_width // self.patch_width

    @property
    def num_patches(self) -> int:
        return self.grid_height * self.grid_width

    @property
    def sequence_length(self) -> int:
        return self.num_patches + 1


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"mgp_str JSON contains duplicate key {key!r}")
        obj[key] = value
    return obj


MAX_CONFIG_FILE_BYTES = 1 * 1024 * 1024
MAX_VOCAB_FILE_BYTES = 32 * 1024 * 1024
MAX_TOKEN_BYTES = 4096
MAX_FP32_WEIGHT_BYTES = 4 << 30


def _read_bounded_bytes(path: Path, max_bytes: int, label: str) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"mgp_str required file is missing: {path}")
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"mgp_str {label} exceeds {max_bytes} bytes: {path}")
    return raw


def parse_json_object_bytes(raw: bytes, source: str) -> dict[str, Any]:
    if b"\x00" in raw:
        raise ValueError(f"mgp_str JSON contains raw NUL byte: {source}")
    try:
        text = raw.decode("utf-8")
        parsed = json.loads(text, object_pairs_hook=_unique_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"mgp_str invalid JSON in {source}: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"mgp_str expects a JSON object in {source}")
    return parsed


def read_json_object(path: Path, *, max_bytes: int = MAX_CONFIG_FILE_BYTES) -> dict[str, Any]:
    raw = _read_bounded_bytes(path, max_bytes, "JSON file")
    return parse_json_object_bytes(raw, str(path))


def _get(obj: dict[str, Any], key: str, default: Any = _MISSING) -> Any:
    if key not in obj:
        if default is _MISSING:
            raise ValueError(f"mgp_str missing required config field {key!r}")
        return default
    value = obj[key]
    if value is None:
        raise ValueError(f"mgp_str config field {key!r} must not be null")
    return value


def _require_int(obj: dict[str, Any], key: str, default: Any = _MISSING) -> int:
    value = _get(obj, key, default)
    if type(value) is not int:
        raise ValueError(f"mgp_str config field {key}={value!r} must be an integer")
    return value


def _require_positive_int(
    obj: dict[str, Any], key: str, default: Any = _MISSING, *, maximum: int = 1 << 20
) -> int:
    value = _require_int(obj, key, default)
    if value < 1 or value > maximum:
        raise ValueError(f"mgp_str config field {key}={value} must be in [1, {maximum}]")
    return value


def _require_bool(obj: dict[str, Any], key: str, default: Any = _MISSING) -> bool:
    value = _get(obj, key, default)
    if type(value) is not bool:
        raise ValueError(f"mgp_str config field {key}={value!r} must be a boolean")
    return value


def _require_number(obj: dict[str, Any], key: str, default: Any = _MISSING) -> float:
    value = _get(obj, key, default)
    if type(value) not in (int, float):
        raise ValueError(f"mgp_str config field {key}={value!r} must be a finite number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"mgp_str config field {key} overflows float") from error
    if not math.isfinite(number):
        raise ValueError(f"mgp_str config field {key}={value!r} must be finite")
    return number


def _parse_hw(value: Any, key: str, *, maximum: int) -> tuple[int, int]:
    if type(value) is int:
        if value < 1 or value > maximum:
            raise ValueError(f"mgp_str {key}={value} must be in [1, {maximum}]")
        return (value, value)
    if isinstance(value, list) and len(value) == 2 and all(type(x) is int for x in value):
        h, w = value[0], value[1]
        if h < 1 or h > maximum or w < 1 or w > maximum:
            raise ValueError(f"mgp_str {key}={value!r} dimensions must be in [1, {maximum}]")
        return (h, w)
    raise ValueError(f"mgp_str {key}={value!r} must be a positive int or [height, width]")


def _parse_triple(obj: dict[str, Any], key: str, default: float) -> tuple[float, float, float]:
    raw = _get(obj, key, [default, default, default])
    f32_max = float(np.finfo(np.float32).max)
    f32_max_int = int(f32_max)
    items = (
        [raw] * 3
        if type(raw) in (int, float)
        else raw
        if isinstance(raw, list) and len(raw) == 3 and all(type(x) in (int, float) for x in raw)
        else None
    )
    if items is None:
        raise ValueError(f"mgp_str preprocessor {key}={raw!r} must be a number or 3-element list")
    values: list[float] = []
    for item in items:
        if type(item) is int and abs(item) > f32_max_int:
            raise ValueError(f"mgp_str preprocessor {key} overflows float32")
        values.append(float(item))
    result: list[float] = []
    f32_max = float(np.finfo(np.float32).max)
    for item in values:
        if not math.isfinite(item) or abs(item) > f32_max:
            raise ValueError(
                f"mgp_str preprocessor {key} contains non-finite or out-of-range float32 value {item!r}"
            )
        f32 = float(np.float32(item))
        if not math.isfinite(f32):
            raise ValueError(f"mgp_str preprocessor {key} overflows float32: {item!r}")
        result.append(f32)
    return (result[0], result[1], result[2])


def _resolve_preprocess(path: Path, image_height: int, image_width: int) -> PreprocessConfig:
    cfg = read_json_object(path)
    proc_types: list[Any] = []
    for k in ("image_processor_type", "feature_extractor_type"):
        if k in cfg:
            if cfg[k] is None:
                raise ValueError(f"mgp_str preprocessor {k} must not be null")
            proc_types.append(cfg[k])
    if not proc_types or any(
        not isinstance(kind, str) or kind not in SUPPORTED_PROCESSORS for kind in proc_types
    ):
        raise ValueError(
            f"mgp_str preprocessor_config.json requires ViTImageProcessor/ViTFeatureExtractor, got {proc_types!r}"
        )
    for k in ("image_processor_type", "feature_extractor_type"):
        if k in cfg and cfg[k] is not None and not isinstance(cfg[k], str):
            raise ValueError(f"mgp_str preprocessor {k} must be a string")

    if not _require_bool(cfg, "do_resize", True):
        raise ValueError("mgp_str requires preprocessor do_resize=true")
    if not _require_bool(cfg, "do_rescale", True):
        raise ValueError("mgp_str requires preprocessor do_rescale=true")
    if not _require_bool(cfg, "do_convert_rgb", True):
        raise ValueError("mgp_str requires preprocessor do_convert_rgb=true")

    size = _get(cfg, "size", {"height": 224, "width": 224})
    if type(size) is int:
        if size < 1:
            raise ValueError(f"mgp_str preprocessor size={size} must be positive")
        height = width = size
    elif (
        isinstance(size, dict)
        and set(size) == {"height", "width"}
        and type(size["height"]) is int
        and type(size["width"]) is int
    ):
        height, width = size["height"], size["width"]
    else:
        raise ValueError(f"mgp_str preprocessor size={size!r} must be int or {{height, width}}")
    if (height, width) != (image_height, image_width):
        raise ValueError(
            f"mgp_str preprocessor size ({height}, {width}) must match config image_size ({image_height}, {image_width})"
        )

    resample = _require_int(cfg, "resample", 2)
    if resample not in SUPPORTED_RESAMPLE:
        raise ValueError(
            f"mgp_str preprocessor resample={resample} must be 2 (bilinear) or 3 (bicubic)"
        )

    rescale_factor = _require_number(cfg, "rescale_factor", 1.0 / 255.0)
    f32_max = float(np.finfo(np.float32).max)
    if rescale_factor <= 0.0 or rescale_factor > f32_max / 255.0:
        raise ValueError(f"mgp_str preprocessor rescale_factor={rescale_factor!r} is invalid")
    rescale_f32 = float(np.float32(rescale_factor))
    max_rescaled_f32 = float(np.float32(255.0 * rescale_factor))
    if not (rescale_f32 > 0.0 and math.isfinite(max_rescaled_f32)):
        raise ValueError(f"mgp_str preprocessor rescale_factor={rescale_factor!r} is invalid")

    do_normalize = _require_bool(cfg, "do_normalize", True)
    mean = _parse_triple(cfg, "image_mean", 0.5)
    std = _parse_triple(cfg, "image_std", 0.5)
    if do_normalize:
        tiny_f32 = float(np.finfo(np.float32).tiny)
        for ch in range(3):
            if std[ch] <= 0.0:
                raise ValueError(f"mgp_str preprocessor image_std[{ch}]={std[ch]} must be positive")
            m32 = np.float32(mean[ch])
            s32 = np.float32(std[ch])
            levels = [
                float(np.float32((np.float32(lvl * rescale_factor) - m32) / s32))
                for lvl in range(256)
            ]
            if not all(math.isfinite(v) for v in levels) or any(
                not (levels[i + 1] - levels[i] >= tiny_f32) for i in range(255)
            ):
                raise ValueError(f"mgp_str preprocessor normalization channel {ch} is degenerate")
    else:
        mean = (0.0, 0.0, 0.0)
        std = (1.0, 1.0, 1.0)

    return PreprocessConfig(
        height=height,
        width=width,
        resample=resample,
        rescale_factor=rescale_factor,
        do_normalize=do_normalize,
        image_mean=mean,
        image_std=std,
    )


def resolve_config(model_dir: str | Path) -> MgpstrBundleConfig:
    root = Path(model_dir)
    cfg = read_json_object(root / "config.json")

    has_model_type = "model_type" in cfg
    if has_model_type:
        model_type = cfg["model_type"]
        if model_type is None:
            raise ValueError("mgp_str config field 'model_type' must not be null")
        if not isinstance(model_type, str) or model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(f"mgp_str expects model_type='mgp-str', got {model_type!r}")

    has_archs = "architectures" in cfg
    if has_archs:
        archs = cfg["architectures"]
        if archs is None:
            raise ValueError("mgp_str config field 'architectures' must not be null")
        if (
            not isinstance(archs, list)
            or not archs
            or not all(isinstance(a, str) for a in archs)
            or not set(archs).issubset(SUPPORTED_ARCHITECTURES)
        ):
            raise ValueError(f"mgp_str unsupported architectures {archs!r}")
    if not has_model_type and not has_archs:
        raise ValueError(
            "mgp_str config.json requires model_type='mgp-str' or Mgpstr architectures"
        )

    image_height, image_width = _parse_hw(
        _get(cfg, "image_size", [32, 128]), "image_size", maximum=4096
    )
    patch_height, patch_width = _parse_hw(_get(cfg, "patch_size", 4), "patch_size", maximum=1024)
    if image_height % patch_height != 0 or image_width % patch_width != 0:
        raise ValueError(
            f"mgp_str image_size ({image_height}, {image_width}) must be divisible by patch_size ({patch_height}, {patch_width})"
        )

    num_channels = _require_positive_int(cfg, "num_channels", 3, maximum=3)
    if num_channels != 3:
        raise ValueError(f"mgp_str requires num_channels=3, got {num_channels}")

    max_token_length = _require_int(cfg, "max_token_length", 27)
    if not 2 <= max_token_length <= 512:
        raise ValueError(f"mgp_str max_token_length={max_token_length} must be in [2, 512]")

    num_character_labels = _require_int(cfg, "num_character_labels", 38)
    if not 2 <= num_character_labels <= 65536:
        raise ValueError(
            f"mgp_str num_character_labels={num_character_labels} must be in [2, 65536]"
        )

    num_bpe_labels = _require_int(cfg, "num_bpe_labels", BPE_VOCAB_SIZE)
    if num_bpe_labels != BPE_VOCAB_SIZE:
        raise ValueError(f"mgp_str num_bpe_labels={num_bpe_labels} must equal {BPE_VOCAB_SIZE}")

    num_wordpiece_labels = _require_int(cfg, "num_wordpiece_labels", WP_VOCAB_SIZE)
    if num_wordpiece_labels != WP_VOCAB_SIZE:
        raise ValueError(
            f"mgp_str num_wordpiece_labels={num_wordpiece_labels} must equal {WP_VOCAB_SIZE}"
        )

    hidden_size = _require_positive_int(cfg, "hidden_size", 768, maximum=16384)
    num_hidden_layers = _require_positive_int(cfg, "num_hidden_layers", 12, maximum=128)
    num_attention_heads = _require_positive_int(cfg, "num_attention_heads", 12, maximum=1024)
    if hidden_size % num_attention_heads != 0:
        raise ValueError(
            f"mgp_str hidden_size={hidden_size} must be divisible by num_attention_heads={num_attention_heads}"
        )
    if hidden_size % A3_GROUPS != 0:
        raise ValueError(
            f"mgp_str hidden_size={hidden_size} must be divisible by A3 conv groups ({A3_GROUPS})"
        )

    seq_len = (image_height // patch_height) * (image_width // patch_width) + 1
    if seq_len > 4096 or num_attention_heads * seq_len * seq_len > (1 << 26):
        raise ValueError(
            f"mgp_str sequence length {seq_len} with {num_attention_heads} heads exceeds supported attention volume"
        )

    mlp_ratio = _require_number(cfg, "mlp_ratio", 4.0)
    if mlp_ratio <= 0.0 or hidden_size * mlp_ratio > 65536:
        raise ValueError(f"mgp_str mlp_ratio={mlp_ratio!r} is out of range")
    mlp_hidden_dim = int(hidden_size * mlp_ratio)
    if mlp_hidden_dim < 1:
        raise ValueError(f"mgp_str mlp_hidden_dim={mlp_hidden_dim} must be positive")

    qkv_bias = _require_bool(cfg, "qkv_bias", True)
    distilled = _require_bool(cfg, "distilled", False)
    if distilled:
        raise ValueError("mgp_str does not support distilled=true checkpoints")

    for rate_key in ("drop_rate", "attn_drop_rate", "drop_path_rate"):
        rate = _require_number(cfg, rate_key, 0.0)
        if not 0.0 <= rate < 1.0:
            raise ValueError(f"mgp_str {rate_key}={rate!r} must be in [0.0, 1.0)")

    if _require_bool(cfg, "output_a3_attentions", False):
        raise ValueError("mgp_str does not support output_a3_attentions=true")

    layer_norm_eps = _require_number(cfg, "layer_norm_eps", 1e-5)
    f32_max = float(np.finfo(np.float32).max)
    if not (0.0 < layer_norm_eps <= f32_max):
        raise ValueError(f"mgp_str layer_norm_eps={layer_norm_eps!r} must be positive in float32")
    eps_f32 = float(np.float32(layer_norm_eps))
    if not (math.isfinite(eps_f32) and eps_f32 > 0.0):
        raise ValueError(f"mgp_str layer_norm_eps={layer_norm_eps!r} must be positive in float32")

    preprocess = _resolve_preprocess(root / "preprocessor_config.json", image_height, image_width)
    resolved = MgpstrBundleConfig(
        image_height=image_height,
        image_width=image_width,
        patch_height=patch_height,
        patch_width=patch_width,
        num_channels=num_channels,
        max_token_length=max_token_length,
        num_character_labels=num_character_labels,
        num_bpe_labels=num_bpe_labels,
        num_wordpiece_labels=num_wordpiece_labels,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        mlp_hidden_dim=mlp_hidden_dim,
        qkv_bias=qkv_bias,
        layer_norm_eps=eps_f32,
        preprocess=preprocess,
        mlp_ratio=mlp_ratio,
    )
    total_fp32_bytes = sum(math.prod(s) * 4 for s in expected_weight_shapes(resolved).values())
    if total_fp32_bytes > MAX_FP32_WEIGHT_BYTES:
        raise ValueError(
            f"mgp_str FP32 parameter bytes ({total_fp32_bytes}) exceed {MAX_FP32_WEIGHT_BYTES}"
        )
    return resolved


def _gpt2_canonical_byte_tokens() -> tuple[str, ...]:
    """Return the 256 GPT-2 ByteLevel Unicode symbols (adapted from openai/gpt-2; see NOTICE)."""
    printable: list[str] = []
    unprintable: list[str] = []
    extra = 256
    for byte in range(256):
        if (33 <= byte <= 126) or (161 <= byte <= 172) or (174 <= byte <= 255):
            printable.append(chr(byte))
        else:
            unprintable.append(chr(extra))
            extra += 1
    return (*printable, *unprintable)


def _gpt2_byte_unicode_chars() -> set[str]:
    return set(_gpt2_canonical_byte_tokens())


def _parse_id_map(source: Path | bytes, expected_size: int, label: str) -> tuple[str, ...]:
    if isinstance(source, bytes):
        if len(source) > MAX_VOCAB_FILE_BYTES:
            raise ValueError(f"mgp_str {label} exceeds {MAX_VOCAB_FILE_BYTES} bytes")
        raw = parse_json_object_bytes(source, label)
    else:
        raw = read_json_object(source, max_bytes=MAX_VOCAB_FILE_BYTES)
    if len(raw) != expected_size:
        raise ValueError(f"mgp_str {label} size {len(raw)} does not match expected {expected_size}")
    tokens: list[str | None] = [None] * expected_size
    for token, idx in raw.items():
        if not isinstance(token, str) or not token:
            raise ValueError(f"mgp_str {label} contains an empty token")
        if type(idx) is not int or not 0 <= idx < expected_size:
            raise ValueError(f"mgp_str {label} maps {token!r} to out-of-range id {idx!r}")
        try:
            encoded = token.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError(f"mgp_str {label} token at id {idx} is not valid UTF-8") from error
        if len(encoded) > MAX_TOKEN_BYTES:
            raise ValueError(f"mgp_str {label} token at id {idx} exceeds {MAX_TOKEN_BYTES} bytes")
        if tokens[idx] is not None:
            raise ValueError(f"mgp_str {label} maps multiple tokens to id {idx}")
        tokens[idx] = token
    return tuple(t for t in tokens if t is not None)


def resolve_vocabularies(
    model_dir: Path,
    gpt2_vocab: Path | bytes,
    bert_vocab: Path | bytes,
    cfg: MgpstrBundleConfig,
) -> Vocabularies:
    char_tokens = _parse_id_map(
        model_dir / "vocab.json", cfg.num_character_labels, "character vocab.json"
    )
    if CHAR_EOS_ID >= len(char_tokens) or char_tokens[CHAR_EOS_ID] != CHAR_EOS_TOKEN:
        raise ValueError(f"mgp_str character vocab must map id {CHAR_EOS_ID} to {CHAR_EOS_TOKEN!r}")

    bpe_tokens = _parse_id_map(gpt2_vocab, cfg.num_bpe_labels, "GPT-2 vocab.json")
    if bpe_tokens[BPE_EOS_ID] != BPE_EOS_TOKEN or bpe_tokens[BPE_EOT_ID] != BPE_EOT_TOKEN:
        raise ValueError("mgp_str BPE vocab does not match GPT-2 EOS / EOT token IDs")
    canon_bytes = _gpt2_canonical_byte_tokens()
    if bpe_tokens[: len(canon_bytes)] != canon_bytes:
        raise ValueError("mgp_str BPE vocab 0..255 does not match canonical GPT-2 byte order")
    allowed_bpe_chars = set(canon_bytes)
    for idx, token in enumerate(bpe_tokens[:BPE_EOT_ID]):
        if not set(token).issubset(allowed_bpe_chars):
            raise ValueError(
                f"mgp_str BPE vocab token at id {idx} contains non-GPT-2 byte-unicode characters"
            )

    if isinstance(bert_vocab, bytes):
        if len(bert_vocab) > MAX_VOCAB_FILE_BYTES:
            raise ValueError(f"mgp_str BERT vocab.txt exceeds {MAX_VOCAB_FILE_BYTES} bytes")
        raw_wp = bert_vocab
        wp_source = "BERT vocab.txt"
    else:
        raw_wp = _read_bounded_bytes(bert_vocab, MAX_VOCAB_FILE_BYTES, "BERT vocab.txt")
        wp_source = str(bert_vocab)
    if b"\x00" in raw_wp:
        raise ValueError(f"mgp_str BERT vocab contains raw NUL byte: {wp_source}")
    try:
        wp_lines = raw_wp.decode("utf-8").removesuffix("\n").split("\n")
    except UnicodeDecodeError as error:
        raise ValueError(f"mgp_str invalid UTF-8 in {wp_source}: {error}") from error
    if (
        len(wp_lines) != cfg.num_wordpiece_labels
        or len(set(wp_lines)) != len(wp_lines)
        or "" in wp_lines
        or wp_lines[0] != "[PAD]"
        or wp_lines[100:104] != ["[UNK]", "[CLS]", WP_EOS_TOKEN, "[MASK]"]
        or any(len(line.encode("utf-8")) > MAX_TOKEN_BYTES for line in wp_lines)
    ):
        raise ValueError("mgp_str WordPiece vocab does not match BERT uncased layout")

    return Vocabularies(
        char_tokens=char_tokens,
        bpe_tokens=bpe_tokens,
        wp_tokens=tuple(wp_lines),
    )


def validate_bpe_tokenizer_bundle(
    files: dict[str, bytes], expected_bpe_tokens: tuple[str, ...]
) -> None:
    """Cross-check GPT-2 config.json, vocab.json, merges.txt, tokenizer.json, and tokenizer_config.json."""
    cfg_json = parse_json_object_bytes(files["config.json"], "gpt2/config.json")
    if cfg_json.get("model_type") != "gpt2":
        raise ValueError("mgp_str gpt2/config.json requires model_type='gpt2'")
    tok_cfg = parse_json_object_bytes(files["tokenizer_config.json"], "gpt2/tokenizer_config.json")
    for key in ("eos_token", "bos_token", "unk_token"):
        if key in tok_cfg and tok_cfg[key] != BPE_EOT_TOKEN:
            raise ValueError(
                f"mgp_str gpt2/tokenizer_config.json {key} must equal {BPE_EOT_TOKEN!r}"
            )
    parsed_bpe = _parse_id_map(files["vocab.json"], len(expected_bpe_tokens), "gpt2/vocab.json")
    if parsed_bpe != expected_bpe_tokens:
        raise ValueError("mgp_str gpt2/vocab.json does not match resolved BPE tokens")
    token_to_id = {tok: idx for idx, tok in enumerate(expected_bpe_tokens)}

    raw_merges = files["merges.txt"]
    if b"\x00" in raw_merges or len(raw_merges) > MAX_VOCAB_FILE_BYTES:
        raise ValueError("mgp_str gpt2/merges.txt is oversized or contains raw NUL")
    try:
        merge_lines = [
            ln
            for ln in raw_merges.decode("utf-8").splitlines()
            if ln and not ln.startswith("#version:")
        ]
    except UnicodeDecodeError as error:
        raise ValueError("mgp_str gpt2/merges.txt is not valid UTF-8") from error
    expected_merge_count = len(expected_bpe_tokens) - 257
    if len(merge_lines) != expected_merge_count:
        raise ValueError(
            f"mgp_str gpt2/merges.txt count {len(merge_lines)} != expected {expected_merge_count}"
        )
    for idx, line in enumerate(merge_lines):
        parts = line.split(" ")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"mgp_str gpt2/merges.txt invalid merge at line {idx}")
        left_id = token_to_id.get(parts[0])
        right_id = token_to_id.get(parts[1])
        target_id = 256 + idx
        if (
            left_id is None
            or right_id is None
            or left_id >= target_id
            or right_id >= target_id
            or expected_bpe_tokens[target_id] != parts[0] + parts[1]
        ):
            raise ValueError(
                f"mgp_str gpt2/merges.txt merge {idx} does not construct BPE id {target_id}"
            )

    tok_json = parse_json_object_bytes(files["tokenizer.json"], "gpt2/tokenizer.json")
    if tok_json.get("version") != "1.0":
        raise ValueError("mgp_str gpt2/tokenizer.json requires version='1.0'")
    dec_obj = tok_json.get("decoder")
    if not isinstance(dec_obj, dict) or dec_obj.get("type") != "ByteLevel":
        raise ValueError("mgp_str gpt2/tokenizer.json requires a ByteLevel decoder")
    model_obj = tok_json.get("model")
    if not isinstance(model_obj, dict) or model_obj.get("type") not in (None, "BPE"):
        raise ValueError("mgp_str gpt2/tokenizer.json requires a BPE model object")
    model_vocab = model_obj.get("vocab")
    if (
        not isinstance(model_vocab, dict)
        or not all(type(v) is int for v in model_vocab.values())
        or model_vocab != token_to_id
    ):
        raise ValueError("mgp_str gpt2/tokenizer.json model.vocab disagrees with vocab.json")
    raw_tok_merges = model_obj.get("merges")
    if not isinstance(raw_tok_merges, list) or not (
        all(isinstance(m, str) for m in raw_tok_merges)
        or all(
            isinstance(m, list) and len(m) == 2 and all(isinstance(p, str) for p in m)
            for m in raw_tok_merges
        )
    ):
        raise ValueError("mgp_str gpt2/tokenizer.json requires a uniform model.merges list")
    norm_tok_merges = [f"{m[0]} {m[1]}" if isinstance(m, list) else m for m in raw_tok_merges]
    if norm_tok_merges != merge_lines:
        raise ValueError("mgp_str gpt2/tokenizer.json model.merges disagrees with merges.txt")
    raw_added = tok_json.get("added_tokens")
    if raw_added is not None and not isinstance(raw_added, list):
        raise ValueError("mgp_str gpt2/tokenizer.json added_tokens must be a list")
    seen_added_ids: set[int] = set()
    for entry in raw_added or ():
        if (
            not isinstance(entry, dict)
            or type(entry.get("id")) is not int
            or not isinstance(entry.get("content"), str)
            or entry["id"] in seen_added_ids
            or not 0 <= entry["id"] < len(expected_bpe_tokens)
            or expected_bpe_tokens[entry["id"]] != entry["content"]
        ):
            raise ValueError("mgp_str gpt2/tokenizer.json added_tokens disagrees with vocab.json")
        seen_added_ids.add(entry["id"])


def validate_wp_tokenizer_bundle(
    files: dict[str, bytes], expected_wp_tokens: tuple[str, ...]
) -> None:
    """Cross-check BERT config.json, vocab.txt, tokenizer.json, and tokenizer_config.json."""
    cfg_json = parse_json_object_bytes(files["config.json"], "bert/config.json")
    if cfg_json.get("model_type") != "bert":
        raise ValueError("mgp_str bert/config.json requires model_type='bert'")
    tok_cfg = parse_json_object_bytes(files["tokenizer_config.json"], "bert/tokenizer_config.json")
    if tok_cfg.get("do_lower_case") is not True:
        raise ValueError("mgp_str bert/tokenizer_config.json requires do_lower_case=true")

    raw_wp = files["vocab.txt"]
    if b"\x00" in raw_wp or len(raw_wp) > MAX_VOCAB_FILE_BYTES:
        raise ValueError("mgp_str bert/vocab.txt is oversized or contains raw NUL")
    wp_lines = tuple(raw_wp.decode("utf-8").removesuffix("\n").split("\n"))
    if wp_lines != expected_wp_tokens:
        raise ValueError("mgp_str bert/vocab.txt does not match resolved WordPiece tokens")
    for idx, tok in enumerate(expected_wp_tokens):
        if not (tok.startswith("[") and tok.endswith("]")) and tok != tok.lower():
            raise ValueError(
                f"mgp_str bert/vocab.txt uncased token at id {idx} contains uppercase characters"
            )
    token_to_id = {tok: idx for idx, tok in enumerate(expected_wp_tokens)}

    tok_json = parse_json_object_bytes(files["tokenizer.json"], "bert/tokenizer.json")
    if tok_json.get("version") != "1.0":
        raise ValueError("mgp_str bert/tokenizer.json requires version='1.0'")
    dec_obj = tok_json.get("decoder")
    if (
        not isinstance(dec_obj, dict)
        or dec_obj.get("type") != "WordPiece"
        or dec_obj.get("prefix") != "##"
        or dec_obj.get("cleanup") is not True
    ):
        raise ValueError("mgp_str bert/tokenizer.json requires a standard WordPiece decoder")
    model_obj = tok_json.get("model")
    if (
        not isinstance(model_obj, dict)
        or model_obj.get("type") not in (None, "WordPiece")
        or "merges" in model_obj
        or model_obj.get("unk_token") != "[UNK]"
        or model_obj.get("continuing_subword_prefix") != "##"
    ):
        raise ValueError("mgp_str bert/tokenizer.json requires a WordPiece model object")
    model_vocab = model_obj.get("vocab")
    if (
        not isinstance(model_vocab, dict)
        or not all(type(v) is int for v in model_vocab.values())
        or model_vocab != token_to_id
    ):
        raise ValueError("mgp_str bert/tokenizer.json model.vocab disagrees with vocab.txt")
    want_special = {0: "[PAD]", 100: "[UNK]", 101: "[CLS]", 102: "[SEP]", 103: "[MASK]"}
    seen_special: dict[int, str] = {}
    raw_wp_added = tok_json.get("added_tokens")
    if raw_wp_added is not None and not isinstance(raw_wp_added, list):
        raise ValueError("mgp_str bert/tokenizer.json added_tokens must be a list")
    seen_wp_added_ids: set[int] = set()
    for entry in raw_wp_added or ():
        if (
            not isinstance(entry, dict)
            or type(entry.get("id")) is not int
            or not isinstance(entry.get("content"), str)
            or entry["id"] in seen_wp_added_ids
            or not 0 <= entry["id"] < len(expected_wp_tokens)
            or expected_wp_tokens[entry["id"]] != entry["content"]
        ):
            raise ValueError("mgp_str bert/tokenizer.json added_tokens disagrees with vocab.txt")
        seen_wp_added_ids.add(entry["id"])
        if entry["id"] in want_special:
            seen_special[entry["id"]] = entry["content"]
    if seen_special and seen_special != want_special:
        raise ValueError("mgp_str bert/tokenizer.json special added_tokens layout is invalid")


def expected_weight_shapes(cfg: MgpstrBundleConfig) -> dict[str, tuple[int, ...]]:
    c = cfg.hidden_size
    group_in = c // A3_GROUPS
    shapes: dict[str, tuple[int, ...]] = {
        "mgp_str.embeddings.cls_token": (1, 1, c),
        "mgp_str.embeddings.pos_embed": (1, cfg.sequence_length, c),
        "mgp_str.embeddings.proj.weight": (c, cfg.num_channels, cfg.patch_height, cfg.patch_width),
        "mgp_str.embeddings.proj.bias": (c,),
    }
    for layer in range(cfg.num_hidden_layers):
        p = f"mgp_str.encoder.blocks.{layer}"
        shapes[f"{p}.norm1.weight"] = (c,)
        shapes[f"{p}.norm1.bias"] = (c,)
        shapes[f"{p}.attn.qkv.weight"] = (3 * c, c)
        if cfg.qkv_bias:
            shapes[f"{p}.attn.qkv.bias"] = (3 * c,)
        shapes[f"{p}.attn.proj.weight"] = (c, c)
        shapes[f"{p}.attn.proj.bias"] = (c,)
        shapes[f"{p}.norm2.weight"] = (c,)
        shapes[f"{p}.norm2.bias"] = (c,)
        shapes[f"{p}.mlp.fc1.weight"] = (cfg.mlp_hidden_dim, c)
        shapes[f"{p}.mlp.fc1.bias"] = (cfg.mlp_hidden_dim,)
        shapes[f"{p}.mlp.fc2.weight"] = (c, cfg.mlp_hidden_dim)
        shapes[f"{p}.mlp.fc2.bias"] = (c,)
    for prefix in ("char_a3_module", "bpe_a3_module", "wp_a3_module"):
        shapes[f"{prefix}.token_norm.weight"] = (c,)
        shapes[f"{prefix}.token_norm.bias"] = (c,)
        shapes[f"{prefix}.tokenLearner.0.weight"] = (c, group_in, 1, 1)
        shapes[f"{prefix}.tokenLearner.1.weight"] = (cfg.max_token_length, c, 1, 1)
        shapes[f"{prefix}.feat.weight"] = (c, group_in, 1, 1)
        shapes[f"{prefix}.norm.weight"] = (c,)
        shapes[f"{prefix}.norm.bias"] = (c,)
    for name, labels in (
        ("char_head", cfg.num_character_labels),
        ("bpe_head", cfg.num_bpe_labels),
        ("wp_head", cfg.num_wordpiece_labels),
    ):
        shapes[f"{name}.weight"] = (labels, c)
        shapes[f"{name}.bias"] = (labels,)
    return shapes
