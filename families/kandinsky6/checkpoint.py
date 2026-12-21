# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration, tokenizer, and safetensors header validation for Kandinsky 6."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Any
import unicodedata

import numpy as np

MAX_JSON_BYTES = 32 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
MAX_PROMPT_TOKENS = 1024
QWEN_TEMPLATE_PREFIX_TOKENS = 129
CLIP_SEQ_LEN = 77
QWEN_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
CLIP_SPLIT_PATTERN = (
    r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
)

# Verbatim prompt template and default negative prompt from Diffusers
# `src/diffusers/pipelines/kandinsky6/pipeline_kandinsky6_ti2va.py`
# (Copyright 2025 The Kandinsky Team and The HuggingFace Team, Apache-2.0; see NOTICE).
PROMPT_TEMPLATE = "\n".join(
    [
        "<|im_start|>system\nYou are a promt engineer. Describe the video in detail.",
        "Describe how the camera moves or shakes, describe the zoom and view angle, whether it follows the objects.",
        "Describe the location of the video, main characters or objects and their action.",
        "Describe the dynamism of the video and presented actions.",
        "Name the visual style of the video: whether it is a professional footage, user generated content, "
        "some kind of animation, video game or scren content.",
        "Describe the visual effects, postprocessing and transitions if they are presented in the video.",
        "Pay attention to the order of key actions shown in the scene.<|im_end|>",
        "<|im_start|>user\n{}<|im_end|>",
    ]
)

DEFAULT_NEGATIVE_PROMPT = (
    "Static, 2D cartoon, cartoon, 2d animation, paintings, images, "
    "worst quality, low quality, ugly, deformed, walking backwards"
)

_DTYPE_ELEMENT_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _parse_finite_json_float(raw_val: str) -> float:
    val = float(raw_val)
    if not math.isfinite(val):
        raise ValueError(f"Overflowing JSON float literal: {raw_val!r}")
    return val


def read_strict_json_with_bytes(
    path: Path, *, max_bytes: int = MAX_JSON_BYTES
) -> tuple[dict[str, Any], bytes]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required Kandinsky 6 JSON file: {path}")
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if not raw or len(raw) > max_bytes:
        raise ValueError(f"JSON file {path} is empty or exceeds {max_bytes} bytes")
    if b"\x00" in raw:
        raise ValueError(f"JSON file {path} contains raw NUL bytes")
    parsed = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_reject_duplicate_pairs,
        parse_float=_parse_finite_json_float,
        parse_constant=lambda c: (_ for _ in ()).throw(
            ValueError(f"Non-finite JSON constant {c!r} in {path}")
        ),
    )
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return parsed, raw


def read_strict_json(path: Path, *, max_bytes: int = MAX_JSON_BYTES) -> dict[str, Any]:
    parsed, _ = read_strict_json_with_bytes(path, max_bytes=max_bytes)
    return parsed


def require_int(
    mapping: dict[str, Any],
    key: str,
    *,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if key not in mapping:
        if default is None:
            raise ValueError(f"Missing required integer field {key!r}")
        value = default
    else:
        value = mapping[key]
        if value is None:
            raise ValueError(f"Integer field {key!r} must not be null")
    if type(value) is not int:
        raise ValueError(f"Field {key!r} must be an exact integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"Field {key!r}={value} is below minimum {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"Field {key!r}={value} exceeds maximum {maximum}")
    return value


def require_bool(mapping: dict[str, Any], key: str, *, default: bool | None = None) -> bool:
    if key not in mapping:
        if default is None:
            raise ValueError(f"Missing required boolean field {key!r}")
        return default
    value = mapping[key]
    if type(value) is not bool:
        raise ValueError(f"Field {key!r} must be a boolean, got {value!r}")
    return value


def require_float(
    mapping: dict[str, Any],
    key: str,
    *,
    default: float | None = None,
    positive: bool = False,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if key not in mapping:
        if default is None:
            raise ValueError(f"Missing required numeric field {key!r}")
        raw = default
    else:
        raw = mapping[key]
        if raw is None:
            raise ValueError(f"Numeric field {key!r} must not be null")
    if type(raw) not in (int, float):
        raise ValueError(f"Field {key!r} must be a finite number, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or abs(val) > float(np.finfo(np.float32).max):
        raise ValueError(f"Field {key!r} must be finite in float32, got {raw!r}")
    # Verify single-precision finiteness as stored on device/host.
    try:
        f32 = struct.unpack("<f", struct.pack("<f", val))[0]
    except OverflowError as err:
        raise ValueError(f"Field {key!r} overflows float32: {raw!r}") from err
    if not math.isfinite(f32):
        raise ValueError(f"Field {key!r} overflows float32: {raw!r}")
    if positive:
        if not (val > 0.0 and f32 > 0.0):
            raise ValueError(
                f"Field {key!r} must be positive with finite float32 reciprocal, got {raw!r}"
            )
        try:
            inv_f32 = struct.unpack("<f", struct.pack("<f", 1.0 / f32))[0]
        except OverflowError as err:
            raise ValueError(
                f"Field {key!r} must be positive with finite float32 reciprocal, got {raw!r}"
            ) from err
        if not math.isfinite(inv_f32):
            raise ValueError(
                f"Field {key!r} must be positive with finite float32 reciprocal, got {raw!r}"
            )
    if minimum is not None and val < minimum:
        raise ValueError(f"Field {key!r}={val} is below minimum {minimum}")
    if maximum is not None and val > maximum:
        raise ValueError(f"Field {key!r}={val} exceeds maximum {maximum}")
    return val


def require_int_tuple(
    mapping: dict[str, Any],
    key: str,
    *,
    default: tuple[int, ...] | None = None,
    length: int | None = None,
    minimum: int = 1,
) -> tuple[int, ...]:
    if key not in mapping:
        if default is None:
            raise ValueError(f"Missing required integer list {key!r}")
        items = list(default)
    else:
        raw = mapping[key]
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"Field {key!r} must be a non-empty list")
        items = raw
    if length is not None and len(items) != length:
        raise ValueError(f"Field {key!r} must have length {length}, got {len(items)}")
    out: list[int] = []
    for idx, item in enumerate(items):
        if type(item) is not int or item < minimum:
            raise ValueError(f"Field {key!r}[{idx}] must be an integer >= {minimum}, got {item!r}")
        out.append(item)
    return tuple(out)


def require_float_tuple(
    mapping: dict[str, Any],
    key: str,
    *,
    default: tuple[float, ...] | None = None,
    length: int,
    positive: bool = True,
) -> tuple[float, ...]:
    if key not in mapping:
        if default is None:
            raise ValueError(f"Missing required float list {key!r}")
        items = list(default)
    else:
        raw = mapping[key]
        if not isinstance(raw, list) or len(raw) != length:
            raise ValueError(f"Field {key!r} must be a list of length {length}")
        items = raw
    out: list[float] = []
    for idx, item in enumerate(items):
        if type(item) not in (int, float):
            raise ValueError(f"Field {key!r}[{idx}] must be a number, got {item!r}")
        val = float(item)
        if not math.isfinite(val) or abs(val) > float(np.finfo(np.float32).max):
            raise ValueError(f"Field {key!r}[{idx}] must be finite in float32")
        try:
            f32 = struct.unpack("<f", struct.pack("<f", val))[0]
        except OverflowError as err:
            raise ValueError(f"Field {key!r}[{idx}] must be finite in float32") from err
        if not math.isfinite(f32):
            raise ValueError(f"Field {key!r}[{idx}] must be finite in float32")
        if positive and not (val > 0.0 and f32 > 0.0):
            raise ValueError(f"Field {key!r}[{idx}] must be positive in float32")
        out.append(val)
    return tuple(out)


@dataclass(frozen=True)
class QwenTextConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    mrope_section: tuple[int, int, int]
    tie_word_embeddings: bool
    pad_token_id: int
    eos_token_id: int


@dataclass(frozen=True)
class ClipTextConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    max_position_embeddings: int
    layer_norm_eps: float
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int


@dataclass(frozen=True)
class TransformerConfig:
    in_visual_dim: int
    out_visual_dim: int
    in_text_dim: int
    in_text_dim2: int
    time_dim: int
    patch_size: tuple[int, int, int]
    model_dim: int
    ff_dim: int
    num_text_blocks: int
    num_visual_blocks: int
    axes_dims: tuple[int, int, int]
    visual_cond: bool
    in_audio_dim: int
    out_audio_dim: int
    model_dim_a: int
    time_dim_a: int
    ff_dim_a: int
    axes_dims_a: tuple[int, int, int]
    audio_freqs_scaling: float
    scale_factor: tuple[float, float, float]
    ca_rope: bool
    cross_gates: bool
    fix_modulation: bool
    visual_token_type_num_embeddings: int

    @property
    def head_dim(self) -> int:
        return sum(self.axes_dims)

    @property
    def num_heads(self) -> int:
        return self.model_dim // self.head_dim

    @property
    def head_dim_a(self) -> int:
        return sum(self.axes_dims_a)

    @property
    def num_heads_a(self) -> int:
        return self.model_dim_a // self.head_dim_a

    @property
    def visual_input_channels(self) -> int:
        return (2 * self.in_visual_dim + 1) if self.visual_cond else self.in_visual_dim


@dataclass(frozen=True)
class VideoVaeConfig:
    in_channels: int
    out_channels: int
    latent_channels: int
    block_out_channels: tuple[int, ...]
    layers_per_block: int
    norm_num_groups: int
    scaling_factor: float
    spatial_compression_ratio: int
    temporal_compression_ratio: int
    mid_block_add_attention: bool


@dataclass(frozen=True)
class AudioVaeConfig:
    mel_bins: int
    latent_channels: int
    hidden_channels: int
    channel_multipliers: tuple[int, ...]
    layers_per_block: int
    sample_rate: int
    hop_length: int
    scaling_factor: float

    @property
    def latent_hop_length(self) -> int:
        return self.hop_length * 2


@dataclass(frozen=True)
class VocoderConfig:
    num_mels: int
    upsample_initial_channel: int
    upsample_rates: tuple[int, ...]
    upsample_kernel_sizes: tuple[int, ...]
    resblock_kernel_sizes: tuple[int, ...]
    resblock_dilation_sizes: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class PiflowConfig:
    num_train_timesteps: int
    shift: float
    n_grid: int
    eps: float
    final_step_size_scale: float
    num_policy_substeps: int


@dataclass(frozen=True)
class Kandinsky6Checkpoint:
    root: Path
    qwen: QwenTextConfig
    clip: ClipTextConfig
    transformer: TransformerConfig
    vae: VideoVaeConfig
    audio_vae: AudioVaeConfig
    vocoder: VocoderConfig
    scheduler: PiflowConfig


class SafetensorsStore:
    """Header-validated safetensors reader supporting single and sharded components."""

    def __init__(self, directory: Path) -> None:
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing component directory: {directory}")
        self.directory = directory
        st_paths = sorted(directory.glob("*.safetensors"))
        if not st_paths:
            raise FileNotFoundError(f"No .safetensors files found in {directory}")
        index_files = sorted(directory.glob("*.safetensors.index.json"))
        if len(index_files) > 1:
            raise ValueError(f"Multiple safetensors index files in {directory}")
        expected_map: dict[str, str] | None = None
        if index_files:
            idx_json = read_strict_json(index_files[0])
            wm = idx_json.get("weight_map")
            if not isinstance(wm, dict) or not wm:
                raise ValueError(f"Invalid weight_map in {index_files[0]}")
            expected_map = {}
            for k, v in wm.items():
                if type(k) is not str or type(v) is not str or not k or not v:
                    raise ValueError(f"Invalid weight_map entry in {index_files[0]}")
                expected_map[k] = v

        self.shard_paths: tuple[Path, ...] = tuple(st_paths)
        self.headers: dict[str, tuple[str, str, tuple[int, ...]]] = {}
        actual_map: dict[str, str] = {}
        for path in st_paths:
            file_size = path.stat().st_size
            if file_size < 8:
                raise ValueError(f"Truncated safetensors file: {path}")
            with path.open("rb") as handle:
                hdr_len = struct.unpack("<Q", handle.read(8))[0]
                if (
                    hdr_len == 0
                    or hdr_len > MAX_SAFETENSORS_HEADER_BYTES
                    or 8 + hdr_len > file_size
                ):
                    raise ValueError(f"Invalid safetensors header length in {path}")
                raw_hdr = handle.read(hdr_len)
            if b"\x00" in raw_hdr:
                raise ValueError(f"Safetensors header contains NUL byte in {path}")
            hdr = json.loads(raw_hdr.decode("utf-8"), object_pairs_hook=_reject_duplicate_pairs)
            if not isinstance(hdr, dict):
                raise ValueError(f"Safetensors header must be a JSON object in {path}")
            data_Limit = file_size - 8 - hdr_len
            shard_spans: list[tuple[int, int]] = []
            for name, meta in hdr.items():
                if name == "__metadata__":
                    if not isinstance(meta, dict) or any(
                        type(mk) is not str or type(mv) is not str for mk, mv in meta.items()
                    ):
                        raise ValueError(f"Invalid __metadata__ map in {path}")
                    continue
                if name in self.headers:
                    raise ValueError(f"Duplicate tensor {name!r} across shards in {directory}")
                if not isinstance(meta, dict):
                    raise ValueError(f"Invalid metadata for tensor {name!r} in {path}")
                dtype = meta.get("dtype")
                shape = meta.get("shape")
                offsets = meta.get("data_offsets")
                if dtype not in _DTYPE_ELEMENT_BYTES:
                    raise ValueError(f"Unsupported tensor dtype {dtype!r} for {name!r} in {path}")
                if not isinstance(shape, list) or any(
                    type(d) is not int or d < 0 or d >= (1 << 64) for d in shape
                ):
                    raise ValueError(f"Invalid tensor shape {shape!r} for {name!r} in {path}")
                if (
                    not isinstance(offsets, list)
                    or len(offsets) != 2
                    or any(type(o) is not int or o < 0 for o in offsets)
                    or offsets[0] > offsets[1]
                    or offsets[1] > data_Limit
                ):
                    raise ValueError(f"Invalid data_offsets for {name!r} in {path}")
                span_bytes = offsets[1] - offsets[0]
                elem_bytes = _DTYPE_ELEMENT_BYTES[dtype]
                # Match safetensors 0.8.0 left-to-right checked 64-bit `usize` product before any
                # zero-dim shortcut so `[2**32, 2**31, 0]` (`2**63`) passes while `[2**32, 2**32, 0]` fails.
                usize_max = (1 << 64) - 1
                max_elems = span_bytes // elem_bytes
                has_zero = any(d == 0 for d in shape)
                numel = 1
                for d in shape:
                    if d == 0:
                        numel = 0
                        break
                    if numel > usize_max // d:
                        raise ValueError(f"Invalid tensor shape {shape!r} for {name!r} in {path}")
                    if not has_zero and numel > max_elems // d:
                        raise ValueError(f"Byte span mismatch for {name!r} in {path}")
                    numel *= d
                expected_bytes = numel * elem_bytes
                if span_bytes != expected_bytes:
                    raise ValueError(f"Byte span mismatch for {name!r} in {path}")
                shard_spans.append((offsets[0], offsets[1]))
                self.headers[name] = (path.name, dtype, tuple(shape))
                actual_map[name] = path.name
            if not shard_spans:
                raise ValueError(f"Empty safetensors shard without tensors: {path}")
            shard_spans.sort()
            if (
                shard_spans[0][0] != 0
                or shard_spans[-1][1] != data_Limit
                or any(
                    shard_spans[i][1] != shard_spans[i + 1][0] for i in range(len(shard_spans) - 1)
                )
            ):
                raise ValueError(f"Non-contiguous or trailing safetensors payload spans in {path}")

        if expected_map is not None and actual_map != expected_map:
            raise ValueError(f"Safetensors index mismatch in {directory}")
        self._readers: dict[str, Any] = {}

    def require(
        self,
        name: str,
        expected_shape: tuple[int, ...],
        *,
        allowed_dtypes: tuple[str, ...] = ("BF16", "F32"),
    ) -> tuple[str, tuple[int, ...]]:
        if name not in self.headers:
            raise ValueError(f"Missing checkpoint tensor {name!r} in {self.directory}")
        _, dtype, shape = self.headers[name]
        if shape != expected_shape:
            raise ValueError(
                f"Tensor {name!r} shape mismatch in {self.directory}: expected {expected_shape}, got {shape}"
            )
        if dtype not in allowed_dtypes:
            raise ValueError(
                f"Tensor {name!r} dtype {dtype!r} not in {allowed_dtypes} in {self.directory}"
            )
        return dtype, shape

    def open_readers(self, stack) -> None:
        from safetensors import safe_open

        for filename in sorted({entry[0] for entry in self.headers.values()}):
            path = self.directory / filename
            self._readers[filename] = stack.enter_context(
                safe_open(str(path), framework="numpy", device="cpu")
            )

    def read_f32(self, name: str):
        import ml_dtypes  # noqa: F401
        import numpy as np

        filename, _, _ = self.headers[name]
        arr = self._readers[filename].get_tensor(name)
        out = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.isfinite(out).all():
            raise ValueError(f"Checkpoint tensor {name!r} in {self.directory} contains NaN or Inf")
        return out


def _validate_qwen_tokenizer(root: Path, vocab_size: int) -> bytes:
    from tokenizers import Tokenizer
    from tokenizers.pre_tokenizers import ByteLevel

    tok_dir = root / "tokenizer"
    tok_json_path = tok_dir / "tokenizer.json"
    tok_cfg = read_strict_json(tok_dir / "tokenizer_config.json")
    if tok_cfg.get("tokenizer_class") not in ("Qwen2Tokenizer", "Qwen2TokenizerFast"):
        raise ValueError("Unsupported Qwen tokenizer_class in tokenizer/tokenizer_config.json")
    if tok_cfg.get("split_special_tokens", False) is not False:
        raise ValueError("Qwen tokenizer must set split_special_tokens=false")
    if tok_cfg.get("add_bos_token", False) is not False:
        raise ValueError("Qwen tokenizer must set add_bos_token=false")
    if tok_cfg.get("padding_side") not in (None, "right") or tok_cfg.get("truncation_side") not in (
        None,
        "right",
    ):
        raise ValueError("Qwen tokenizer must use right padding and right truncation")
    if (
        "fast_tokenizer_files" in tok_cfg
        or "tokenizer_file" in tok_cfg
        or "tokenizer_object" in tok_cfg
        or (tok_dir / "added_tokens.json").exists()
    ):
        raise ValueError(
            "Qwen tokenizer must not configure fast_tokenizer_files, tokenizer_file, tokenizer_object, or added_tokens.json"
        )
    q_pad_tok = tok_cfg.get("pad_token")
    if q_pad_tok is not None and not (
        q_pad_tok == "<|endoftext|>"
        or (isinstance(q_pad_tok, dict) and q_pad_tok.get("content") == "<|endoftext|>")
    ):
        raise ValueError("Qwen tokenizer pad_token must be '<|endoftext|>'")

    spec, raw_bytes = read_strict_json_with_bytes(tok_json_path)
    if spec.get("version") != "1.0":
        raise ValueError("Qwen tokenizer.json version must be '1.0'")
    if spec.get("truncation") is not None or spec.get("padding") is not None:
        raise ValueError("Qwen tokenizer.json must not embed fixed truncation or padding")
    if spec.get("normalizer") != {"type": "NFC"}:
        raise ValueError("Qwen tokenizer.json normalizer must be NFC")
    pre = spec.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        raise ValueError("Qwen tokenizer.json pre_tokenizer must be a Sequence")
    steps = pre.get("pretokenizers")
    if (
        not isinstance(steps, list)
        or len(steps) != 2
        or not isinstance(steps[0], dict)
        or not isinstance(steps[1], dict)
        or steps[0].get("type") != "Split"
        or steps[0].get("pattern") != {"Regex": QWEN_SPLIT_PATTERN}
        or steps[0].get("behavior") != "Isolated"
        or steps[0].get("invert") is not False
        or steps[1].get("type") != "ByteLevel"
        or steps[1].get("add_prefix_space") is not False
        or steps[1].get("use_regex") is not False
    ):
        raise ValueError(
            "Qwen tokenizer.json pre_tokenizer does not match Qwen2.5 ByteLevel layout"
        )
    post = spec.get("post_processor")
    if (
        not isinstance(post, dict)
        or post.get("type") != "ByteLevel"
        or post.get("add_prefix_space") is not False
    ):
        raise ValueError(
            "Qwen tokenizer.json post_processor must be ByteLevel without prefix space"
        )
    dec = spec.get("decoder")
    if not isinstance(dec, dict) or dec.get("type") != "ByteLevel":
        raise ValueError("Qwen tokenizer.json decoder must be ByteLevel")

    model = spec.get("model")
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("unk_token") is not None
        or model.get("continuing_subword_prefix") not in (None, "")
        or model.get("end_of_word_suffix") not in (None, "")
        or model.get("byte_fallback", False) is not False
        or model.get("ignore_merges", False) is not False
    ):
        raise ValueError("Unsupported Qwen BPE model options in tokenizer/tokenizer.json")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("Qwen tokenizer.json vocab must be a non-empty object")
    if set(ByteLevel.alphabet()).difference(vocab):
        raise ValueError("Qwen tokenizer.json vocab is missing ByteLevel base byte tokens")
    base_count = len(vocab)
    if base_count > vocab_size:
        raise ValueError(
            f"Qwen tokenizer.json base vocab ({base_count}) exceeds embedding vocab_size ({vocab_size})"
        )
    seen = [False] * base_count
    for tok_str, tok_id in vocab.items():
        if (
            type(tok_str) is not str
            or not tok_str
            or type(tok_id) is not int
            or not (0 <= tok_id < base_count)
        ):
            raise ValueError(
                "Qwen tokenizer.json base vocab IDs must be contiguous [0, len(vocab))"
            )
        if seen[tok_id]:
            raise ValueError(f"Duplicate base token ID {tok_id} in Qwen tokenizer.json")
        seen[tok_id] = True

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("Qwen tokenizer.json merges must be a list")
    use_pairs = bool(merges) and isinstance(merges[0], list)
    seen_merges: set[tuple[str, str]] = set()
    for rule in merges:
        if use_pairs:
            if (
                not isinstance(rule, list)
                or len(rule) != 2
                or any(type(p) is not str or not p for p in rule)
            ):
                raise ValueError("Mixed or malformed pair merge in Qwen tokenizer.json")
            left, right = rule[0], rule[1]
        else:
            if type(rule) is not str or rule.count(" ") != 1:
                raise ValueError("Mixed or malformed string merge in Qwen tokenizer.json")
            left, right = rule.split(" ")
            if not left or not right:
                raise ValueError("Empty operand in Qwen merge rule")
        if left not in vocab or right not in vocab or (left + right) not in vocab:
            raise ValueError("Qwen merge rule references token absent from base vocab")
        if (left, right) in seen_merges:
            raise ValueError("Duplicate merge rule in Qwen tokenizer.json")
        seen_merges.add((left, right))

    added = spec.get("added_tokens", [])
    if not isinstance(added, list):
        raise ValueError("Qwen added_tokens must be a list")
    expected_added_id = base_count
    seen_added_nfc: set[str] = set()
    seen_added_raw: set[str] = set()
    for item in added:
        if (
            not isinstance(item, dict)
            or type(item.get("id")) is not int
            or item["id"] != expected_added_id
            or item["id"] >= vocab_size
            or type(item.get("content")) is not str
            or not (1 <= len(item["content"].encode("utf-8")) <= 256)
            or type(item.get("special")) is not bool
            or type(item.get("normalized", False)) is not bool
            or any(
                item.get(flag, False) is not False for flag in ("single_word", "lstrip", "rstrip")
            )
        ):
            raise ValueError(f"Unsupported or non-contiguous Qwen added_token entry: {item!r}")
        content = item["content"]
        if content in vocab:
            raise ValueError(f"Qwen added_token {content!r} collides with base vocab")
        if item.get("normalized", False) is True:
            nfc_key = unicodedata.normalize("NFC", content)
            if not (1 <= len(nfc_key.encode("utf-8")) <= 256):
                raise ValueError(f"NFC-normalized Qwen added_token exceeds 256 bytes: {content!r}")
            if nfc_key in seen_added_nfc:
                raise ValueError(f"Duplicate or NFC-colliding Qwen added_token: {content!r}")
            seen_added_nfc.add(nfc_key)
        else:
            if content in seen_added_raw:
                raise ValueError(f"Duplicate Qwen added_token: {content!r}")
            seen_added_raw.add(content)
        expected_added_id += 1

    backend_tok = Tokenizer.from_str(raw_bytes.decode("utf-8"))
    prefix_text = PROMPT_TEMPLATE.split("{}", 1)[0]
    prefix_ids = backend_tok.encode(prefix_text, add_special_tokens=False).ids
    if len(prefix_ids) != QWEN_TEMPLATE_PREFIX_TOKENS:
        raise ValueError(
            f"Qwen prompt template prefix encoded to {len(prefix_ids)} tokens, expected {QWEN_TEMPLATE_PREFIX_TOKENS}"
        )
    if (
        backend_tok.token_to_id("<|endoftext|>") != 151643
        or backend_tok.token_to_id("<|im_end|>") != 151645
    ):
        raise ValueError(
            "Qwen special token IDs disagree with expected <|endoftext|>/<|im_end|> IDs"
        )
    return raw_bytes


def _validate_clip_tokenizer(root: Path, vocab_size: int, max_pos: int) -> bytes:
    from tokenizers import Tokenizer
    from tokenizers.pre_tokenizers import ByteLevel

    tok_dir = root / "tokenizer_2"
    tok_json_path = tok_dir / "tokenizer.json"
    tok_cfg = read_strict_json(tok_dir / "tokenizer_config.json")
    if tok_cfg.get("tokenizer_class") not in ("CLIPTokenizer", "CLIPTokenizerFast"):
        raise ValueError("Unsupported CLIP tokenizer_class in tokenizer_2/tokenizer_config.json")
    if tok_cfg.get("do_lower_case", True) is not True:
        raise ValueError("CLIP tokenizer_2 must have do_lower_case=true")
    if (
        tok_cfg.get("padding_side", "right") != "right"
        or tok_cfg.get("truncation_side", "right") != "right"
    ):
        raise ValueError("CLIP tokenizer_2 must use right padding and right truncation")
    if (
        "fast_tokenizer_files" in tok_cfg
        or "tokenizer_file" in tok_cfg
        or "tokenizer_object" in tok_cfg
        or (tok_dir / "added_tokens.json").exists()
    ):
        raise ValueError(
            "CLIP tokenizer_2 must not configure fast_tokenizer_files, tokenizer_file, tokenizer_object, or added_tokens.json"
        )

    def _check_clip_tok_entry(
        tok_v: Any,
        expected_tok: str,
        *,
        expected_norm: bool | None = None,
        require_added_token_obj: bool = False,
    ) -> None:
        if not require_added_token_obj and (tok_v is None or tok_v == expected_tok):
            return
        if not isinstance(tok_v, dict) or tok_v.get("content") != expected_tok:
            raise ValueError(f"CLIP tokenizer_2 special token must equal {expected_tok!r}")
        for f_name in ("single_word", "lstrip", "rstrip"):
            if tok_v.get(f_name, False) is not False:
                raise ValueError(f"Unsupported CLIP AddedToken flag {f_name}=true")
        if tok_v.get("special", True) is not True:
            raise ValueError("CLIP AddedToken must have special=true")
        if (
            expected_norm is not None
            and "normalized" in tok_v
            and tok_v["normalized"] is not expected_norm
        ):
            raise ValueError(f"CLIP AddedToken normalized mismatch for {expected_tok!r}")

    _check_clip_tok_entry(tok_cfg.get("pad_token"), "<|endoftext|>", expected_norm=False)
    for key_name, expected_tok, exp_norm in (
        ("bos_token", "<|startoftext|>", True),
        ("eos_token", "<|endoftext|>", False),
        ("unk_token", "<|endoftext|>", False),
    ):
        _check_clip_tok_entry(tok_cfg.get(key_name), expected_tok, expected_norm=exp_norm)
    for extra_sp_key in (
        "additional_special_tokens",
        "extra_special_tokens",
        "model_specific_special_tokens",
        "cls_token",
        "sep_token",
        "mask_token",
    ):
        if tok_cfg.get(extra_sp_key) not in (None, [], {}):
            raise ValueError(f"Unsupported extra CLIP special token field {extra_sp_key!r}")
    allowed_tok_suffix_keys = {"bos_token", "eos_token", "unk_token", "pad_token"}
    for cfg_k in tok_cfg:
        if cfg_k.endswith("_token") and cfg_k not in allowed_tok_suffix_keys:
            if tok_cfg[cfg_k] is not None:
                raise ValueError(f"Unsupported custom CLIP special token field {cfg_k!r}")
    sp_map_path = tok_dir / "special_tokens_map.json"
    if sp_map_path.is_file():
        sp_map = read_strict_json(sp_map_path)
        allowed_sp_keys = {"bos_token", "eos_token", "unk_token", "pad_token"}
        if not set(sp_map.keys()).issubset(allowed_sp_keys):
            raise ValueError("Unsupported keys in tokenizer_2/special_tokens_map.json")
        _check_clip_tok_entry(sp_map.get("bos_token"), "<|startoftext|>", expected_norm=True)
        for ek in ("eos_token", "unk_token", "pad_token"):
            _check_clip_tok_entry(sp_map.get(ek), "<|endoftext|>", expected_norm=False)
    if tok_cfg.get("split_special_tokens", False) is not False:
        raise ValueError("CLIP tokenizer_2 split_special_tokens=true is not supported")
    if "added_tokens_decoder" in tok_cfg:
        at_dec = tok_cfg["added_tokens_decoder"]
        if not isinstance(at_dec, dict) or set(at_dec.keys()) != {
            str(vocab_size - 2),
            str(vocab_size - 1),
        }:
            raise ValueError("CLIP tokenizer_2 added_tokens_decoder disagrees with BOS/EOS IDs")
        _check_clip_tok_entry(
            at_dec[str(vocab_size - 2)],
            "<|startoftext|>",
            expected_norm=True,
            require_added_token_obj=True,
        )
        _check_clip_tok_entry(
            at_dec[str(vocab_size - 1)],
            "<|endoftext|>",
            expected_norm=False,
            require_added_token_obj=True,
        )
    if require_int(tok_cfg, "model_max_length", default=CLIP_SEQ_LEN) != max_pos:
        raise ValueError(
            "CLIP tokenizer_config.json model_max_length disagrees with text_encoder_2"
        )

    spec, raw_bytes = read_strict_json_with_bytes(tok_json_path)
    if spec.get("version") != "1.0":
        raise ValueError("CLIP tokenizer.json version must be '1.0'")
    if spec.get("truncation") is not None or spec.get("padding") is not None:
        raise ValueError("CLIP tokenizer.json must not embed fixed truncation or padding")
    norm = spec.get("normalizer")
    expected_norm = {
        "type": "Sequence",
        "normalizers": [
            {"type": "NFC"},
            {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
            {"type": "Lowercase"},
        ],
    }
    if norm != expected_norm:
        raise ValueError(
            "CLIP tokenizer_2 normalizer does not match expected NFC+whitespace+Lowercase sequence"
        )
    pre = spec.get("pre_tokenizer")
    if (
        not isinstance(pre, dict)
        or pre.get("type") != "Sequence"
        or not isinstance(pre.get("pretokenizers"), list)
        or len(pre["pretokenizers"]) != 2
        or pre["pretokenizers"][0].get("type") != "Split"
        or pre["pretokenizers"][0].get("pattern") != {"Regex": CLIP_SPLIT_PATTERN}
        or pre["pretokenizers"][0].get("behavior") != "Removed"
        or pre["pretokenizers"][0].get("invert") is not True
        or pre["pretokenizers"][1].get("type") != "ByteLevel"
        or pre["pretokenizers"][1].get("add_prefix_space") is not False
        or pre["pretokenizers"][1].get("use_regex") is not True
    ):
        raise ValueError("CLIP tokenizer_2 pre_tokenizer does not match expected CLIP layout")
    post = spec.get("post_processor")
    if (
        not isinstance(post, dict)
        or post.get("type") != "RobertaProcessing"
        or post.get("cls") != ["<|startoftext|>", vocab_size - 2]
        or post.get("sep") != ["<|endoftext|>", vocab_size - 1]
    ):
        raise ValueError(
            "CLIP tokenizer_2 post_processor must frame with <|startoftext|> and <|endoftext|>"
        )
    dec = spec.get("decoder")
    expected_dec = {
        "type": "ByteLevel",
        "add_prefix_space": True,
        "trim_offsets": True,
        "use_regex": True,
    }
    if dec != expected_dec:
        raise ValueError("CLIP tokenizer_2 decoder does not match expected ByteLevel layout")
    model = spec.get("model")
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or model.get("end_of_word_suffix") != "</w>"
        or model.get("unk_token") != "<|endoftext|>"
        or model.get("continuing_subword_prefix") not in (None, "")
        or model.get("byte_fallback", False) is not False
        or model.get("ignore_merges", False) is not False
        or model.get("dropout") is not None
    ):
        raise ValueError("Unsupported CLIP BPE model options in tokenizer_2/tokenizer.json")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or len(vocab) != vocab_size:
        raise ValueError(
            f"CLIP vocab size ({len(vocab) if isinstance(vocab, dict) else 'invalid'}) != {vocab_size}"
        )
    if (
        vocab.get("<|startoftext|>") != vocab_size - 2
        or vocab.get("<|endoftext|>") != vocab_size - 1
    ):
        raise ValueError("CLIP BOS/EOS IDs must occupy vocab_size - 2 and vocab_size - 1")
    added = spec.get("added_tokens")
    expected_added = [
        {
            "id": vocab_size - 2,
            "content": "<|startoftext|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": True,
            "special": True,
        },
        {
            "id": vocab_size - 1,
            "content": "<|endoftext|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
    ]
    if added != expected_added:
        raise ValueError("CLIP added_tokens do not match expected BOS/EOS layout")
    seen = [False] * vocab_size
    for tok_str, tok_id in vocab.items():
        if (
            type(tok_str) is not str
            or not tok_str
            or type(tok_id) is not int
            or not (0 <= tok_id < vocab_size)
        ):
            raise ValueError("CLIP vocab IDs must be contiguous [0, vocab_size)")
        if seen[tok_id]:
            raise ValueError(f"Duplicate CLIP vocab ID {tok_id}")
        seen[tok_id] = True
    for sym in ByteLevel.alphabet():
        if sym not in vocab or (sym + "</w>") not in vocab:
            raise ValueError(f"CLIP vocab missing byte symbol {sym!r}")
    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("CLIP merges must be a list")
    use_pairs = bool(merges) and isinstance(merges[0], list)
    seen_merges: set[tuple[str, str]] = set()
    for rule in merges:
        if use_pairs:
            if (
                not isinstance(rule, list)
                or len(rule) != 2
                or any(type(p) is not str or not p for p in rule)
            ):
                raise ValueError("Mixed or malformed pair merge in CLIP tokenizer.json")
            left, right = rule[0], rule[1]
        else:
            if type(rule) is not str or rule.count(" ") != 1:
                raise ValueError("Mixed or malformed string merge in CLIP tokenizer.json")
            left, right = rule.split(" ")
            if not left or not right:
                raise ValueError("Empty operand in CLIP merge rule")
        if left not in vocab or right not in vocab or (left + right) not in vocab:
            raise ValueError("CLIP merge rule references unknown token")
        if (left, right) in seen_merges:
            raise ValueError("Duplicate CLIP merge rule")
        seen_merges.add((left, right))

    Tokenizer.from_str(raw_bytes.decode("utf-8"))
    return raw_bytes


def _reject_unsafe_component_config(cfg_obj: dict[str, Any], label: str) -> None:
    if "quantization_config" in cfg_obj and cfg_obj["quantization_config"] is not None:
        raise ValueError(f"Unsupported quantization_config in {label}")
    for k in ("custom_kernels", "kernel_config"):
        if k in cfg_obj and cfg_obj[k] is not None:
            raise ValueError(f"Unsupported hub kernel configuration {k!r} in {label}")
    for k in ("attn_implementation", "_attn_implementation"):
        if k in cfg_obj and cfg_obj[k] not in (None, "eager", "sdpa"):
            raise ValueError(f"Unsupported attention implementation {cfg_obj[k]!r} in {label}")


def _parse_transformer_config(
    t_raw: dict[str, Any], *, n_grid: int, qwen_hidden_size: int, clip_hidden_size: int
) -> TransformerConfig:
    _reject_unsafe_component_config(t_raw, "transformer/config.json")
    model_dim = require_int(t_raw, "model_dim", default=4096, minimum=16, maximum=16384)
    if model_dim % 2 != 0:
        raise ValueError("transformer model_dim must be even")
    time_dim = require_int(t_raw, "time_dim", default=1024, minimum=16, maximum=8192)
    ff_dim = require_int(t_raw, "ff_dim", default=16384, minimum=16, maximum=65536)
    axes_dims = require_int_tuple(t_raw, "axes_dims", default=(32, 48, 48), length=3, minimum=2)
    if any(d % 2 != 0 or d > 512 for d in axes_dims):
        raise ValueError(f"transformer axes_dims must be even integers <= 512, got {axes_dims}")
    head_dim = sum(axes_dims)
    if model_dim % head_dim != 0:
        raise ValueError(
            f"transformer model_dim={model_dim} is not divisible by sum(axes_dims)={head_dim}"
        )

    model_dim_a = require_int(t_raw, "model_dim_a", default=model_dim, minimum=16, maximum=16384)
    if model_dim_a % 2 != 0:
        raise ValueError("transformer model_dim_a must be even")
    time_dim_a = require_int(t_raw, "time_dim_a", default=time_dim, minimum=16, maximum=8192)
    ff_dim_a = require_int(t_raw, "ff_dim_a", default=ff_dim, minimum=16, maximum=65536)
    axes_dims_a = require_int_tuple(t_raw, "axes_dims_a", default=axes_dims, length=3, minimum=2)
    if any(d % 2 != 0 or d > 512 for d in axes_dims_a):
        raise ValueError(f"transformer axes_dims_a must be even integers <= 512, got {axes_dims_a}")
    head_dim_a = sum(axes_dims_a)
    if model_dim_a % head_dim_a != 0:
        raise ValueError(
            f"transformer model_dim_a={model_dim_a} is not divisible by sum(axes_dims_a)={head_dim_a}"
        )

    patch_size = require_int_tuple(t_raw, "patch_size", default=(1, 2, 2), length=3, minimum=1)
    if patch_size[0] != 1 or any(p > 16 for p in patch_size):
        raise ValueError(
            f"Kandinsky 6 TI2VA requires patch_size[0]==1 and patch_size[i]<=16, got {patch_size}"
        )
    visual_cond = require_bool(t_raw, "visual_cond", default=True)
    if not visual_cond:
        raise ValueError("Kandinsky 6 TI2VA requires visual_cond=true")
    vis_tok_types = require_int(
        t_raw, "visual_token_type_num_embeddings", default=0, minimum=2, maximum=16
    )
    in_vis = require_int(t_raw, "in_visual_dim", default=16, minimum=1, maximum=256)
    out_vis = require_int(t_raw, "out_visual_dim", default=16, minimum=2, maximum=4096)
    in_aud = require_int(t_raw, "in_audio_dim", default=20, minimum=1, maximum=256)
    out_aud = require_int(t_raw, "out_audio_dim", default=20, minimum=2, maximum=4096)
    if out_vis != in_vis * n_grid:
        raise ValueError(
            f"out_visual_dim={out_vis} must equal in_visual_dim * n_grid ({in_vis * n_grid})"
        )
    if out_aud != in_aud * n_grid:
        raise ValueError(
            f"out_audio_dim={out_aud} must equal in_audio_dim * n_grid ({in_aud * n_grid})"
        )
    in_text_dim = require_int(t_raw, "in_text_dim", default=3584, minimum=16, maximum=16384)
    in_text_dim2 = require_int(t_raw, "in_text_dim2", default=768, minimum=16, maximum=8192)
    if in_text_dim != qwen_hidden_size or in_text_dim2 != clip_hidden_size:
        raise ValueError(
            "Transformer text input dims do not match text_encoder / text_encoder_2 hidden sizes"
        )
    if require_bool(t_raw, "text_token_padding", default=False) is not True:
        raise ValueError("Kandinsky 6 transformer requires text_token_padding=true")
    tr_cfg = TransformerConfig(
        in_visual_dim=in_vis,
        out_visual_dim=out_vis,
        in_text_dim=in_text_dim,
        in_text_dim2=in_text_dim2,
        time_dim=time_dim,
        patch_size=(patch_size[0], patch_size[1], patch_size[2]),
        model_dim=model_dim,
        ff_dim=ff_dim,
        num_text_blocks=require_int(t_raw, "num_text_blocks", default=4, minimum=1, maximum=32),
        num_visual_blocks=require_int(
            t_raw, "num_visual_blocks", default=60, minimum=1, maximum=128
        ),
        axes_dims=(axes_dims[0], axes_dims[1], axes_dims[2]),
        visual_cond=visual_cond,
        in_audio_dim=in_aud,
        out_audio_dim=out_aud,
        model_dim_a=model_dim_a,
        time_dim_a=time_dim_a,
        ff_dim_a=ff_dim_a,
        axes_dims_a=(axes_dims_a[0], axes_dims_a[1], axes_dims_a[2]),
        audio_freqs_scaling=require_float(
            t_raw, "audio_freqs_scaling", default=1.0, positive=True, maximum=1.0e6
        ),
        scale_factor=require_float_tuple(
            t_raw, "scale_factor", default=(1.0, 2.0, 2.0), length=3, positive=True
        ),
        ca_rope=require_bool(t_raw, "ca_rope", default=False),
        cross_gates=require_bool(t_raw, "cross_gates", default=False),
        fix_modulation=require_bool(t_raw, "fix_modulation", default=False),
        visual_token_type_num_embeddings=vis_tok_types,
    )
    if not tr_cfg.fix_modulation and tr_cfg.time_dim != tr_cfg.time_dim_a:
        raise ValueError(
            "fix_modulation=false with unequal time_dim and time_dim_a is incompatible with Kandinsky6FusedTransformerDecoderBlock"
        )
    if tr_cfg.head_dim > 128 or tr_cfg.head_dim_a > 128:
        raise ValueError(
            f"Transformer attention head widths ({tr_cfg.head_dim}, {tr_cfg.head_dim_a}) exceed maximum supported 128"
        )
    if tr_cfg.ca_rope and tr_cfg.head_dim != tr_cfg.head_dim_a:
        raise ValueError(
            f"ca_rope=true requires equal visual and audio head_dim ({tr_cfg.head_dim} vs {tr_cfg.head_dim_a})"
        )
    for sf_v in tr_cfg.scale_factor:
        sf_f32 = np.float32(sf_v)
        if not (np.isfinite(sf_f32) and sf_f32 > 0 and np.isfinite(np.float32(128.0) / sf_f32)):
            raise ValueError(f"transformer scale_factor={sf_v} overflows RoPE3D in float32")
    af_f32 = np.float32(tr_cfg.audio_freqs_scaling)
    if not (np.isfinite(af_f32) and af_f32 > 0 and np.isfinite(np.float32(2048.0) * af_f32)):
        raise ValueError("transformer audio_freqs_scaling overflows RoPE1D in float32")
    return tr_cfg


def load_and_validate_checkpoint(
    model_dir: Path,
) -> tuple[Kandinsky6Checkpoint, dict[str, SafetensorsStore], bytes, bytes]:
    index = read_strict_json(model_dir / "model_index.json")
    if index.get("_class_name") != "Kandinsky6TI2VAPipeline":
        raise ValueError(f"Expected Kandinsky6TI2VAPipeline, got {index.get('_class_name')!r}")
    expected_components = {
        "transformer": ["diffusers", "Kandinsky6Transformer3DModel"],
        "vae": ["diffusers", "AutoencoderKLHunyuanVideo"],
        "scheduler": ["diffusers", "PiflowScheduler"],
        "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
        "tokenizer": ["transformers", "Qwen2_5_VLProcessor"],
        "text_encoder_2": ["transformers", "CLIPTextModel"],
        "tokenizer_2": ["transformers", "CLIPTokenizer"],
        "audio_vae": ["diffusers", "MMAudioVAE"],
        "vocoder": ["diffusers", "MMAudioVocoder"],
    }
    for comp_name, expected_spec in expected_components.items():
        if index.get(comp_name) != expected_spec:
            raise ValueError(f"Unsupported model_index[{comp_name!r}]: {index.get(comp_name)!r}")

    # Reject PEFT adapter metadata, audio_tokenizer sidecars, and dynamic auto_map entries.
    if (model_dir / "audio_tokenizer").exists() or (
        model_dir / "tokenizer/audio_tokenizer"
    ).exists():
        raise ValueError("Unsupported audio_tokenizer sidecar in Kandinsky 6 checkpoint")
    adapter_markers = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
    for sub in (Path("."), *(Path(c) for c in expected_components)):
        sub_dir = model_dir / sub
        for marker in adapter_markers:
            if (sub_dir / marker).exists():
                raise ValueError(f"Unsupported PEFT adapter artifact in checkpoint: {sub / marker}")
        if sub != Path(".") and sub_dir.is_dir():
            for jf in sorted(sub_dir.glob("*.json")):
                if jf.name.endswith(".safetensors.index.json"):
                    continue
                jdoc = read_strict_json(jf)
                if "auto_map" in jdoc and jdoc["auto_map"] is not None:
                    raise ValueError(f"Unsupported dynamic auto_map entry in {sub / jf.name}")
                if "audio_tokenizer" in jdoc and jdoc["audio_tokenizer"] is not None:
                    raise ValueError(f"Unsupported audio_tokenizer entry in {sub / jf.name}")

    # 1. Qwen2.5-VL text_encoder config
    q_raw = read_strict_json(model_dir / "text_encoder" / "config.json")
    _reject_unsafe_component_config(q_raw, "text_encoder/config.json")
    if isinstance(q_raw.get("vision_config"), dict):
        _reject_unsafe_component_config(
            q_raw["vision_config"], "text_encoder/config.json:vision_config"
        )
    if q_raw.get("model_type") != "qwen2_5_vl" or q_raw.get("architectures") != [
        "Qwen2_5_VLForConditionalGeneration"
    ]:
        raise ValueError("text_encoder/config.json must declare Qwen2_5_VLForConditionalGeneration")
    if "text_config" in q_raw and q_raw["text_config"] is not None:
        raise ValueError(
            "Nested text_config in text_encoder/config.json is unsupported; expected flat Qwen2.5-VL layout"
        )
    if q_raw.get("hidden_act", "silu") != "silu":
        raise ValueError("Qwen2.5-VL text encoder requires hidden_act='silu'")
    if require_bool(q_raw, "use_sliding_window", default=False) is not False:
        raise ValueError("Sliding-window Qwen2.5-VL text encoder is not supported")
    q_num_layers = require_int(q_raw, "num_hidden_layers", minimum=1, maximum=128)
    if "layer_types" in q_raw and q_raw["layer_types"] is not None:
        lt = q_raw["layer_types"]
        if (
            not isinstance(lt, list)
            or len(lt) != q_num_layers
            or any(type(item) is not str or item != "full_attention" for item in lt)
        ):
            raise ValueError("Qwen2.5-VL layer_types must be full_attention across all layers")
    q_hidden = require_int(q_raw, "hidden_size", minimum=16, maximum=16384)
    q_heads = require_int(q_raw, "num_attention_heads", minimum=1, maximum=256)
    q_kv_heads = require_int(q_raw, "num_key_value_heads", default=8, minimum=1, maximum=q_heads)
    if q_hidden % q_heads != 0 or q_heads % q_kv_heads != 0:
        raise ValueError("Qwen2.5-VL hidden_size and head counts must divide evenly")
    q_head_dim = q_hidden // q_heads
    if q_head_dim % 2 != 0:
        raise ValueError("Qwen2.5-VL head_dim must be even")
    if "rope_parameters" in q_raw and q_raw["rope_parameters"] is not None:
        raise ValueError("Unsupported top-level rope_parameters in Qwen2.5-VL config.json")
    rope_scaling = q_raw.get("rope_scaling")
    if (
        not isinstance(rope_scaling, dict)
        or rope_scaling.get("type") not in ("mrope", "default")
        or not set(rope_scaling.keys()).issubset(
            {"type", "mrope_section", "rope_type", "rope_theta"}
        )
        or (
            "rope_type" in rope_scaling
            and rope_scaling["rope_type"] not in (None, "mrope", "default")
        )
    ):
        raise ValueError("Qwen2.5-VL rope_scaling must declare mrope or default without extra keys")
    mrope_sec = require_int_tuple(rope_scaling, "mrope_section", length=3, minimum=1)
    if sum(mrope_sec) * 2 != q_head_dim:
        raise ValueError("Qwen2.5-VL mrope_section must sum to head_dim // 2")
    top_theta = require_float(q_raw, "rope_theta", default=1000000.0, positive=True)
    if "rope_theta" in rope_scaling and rope_scaling["rope_theta"] is not None:
        nested_theta = require_float(rope_scaling, "rope_theta", positive=True)
        if "rope_theta" in q_raw and q_raw["rope_theta"] is not None and nested_theta != top_theta:
            raise ValueError("Conflicting Qwen2.5-VL rope_theta between top-level and rope_scaling")
        eff_qwen_theta = nested_theta
    else:
        eff_qwen_theta = top_theta
    qwen_cfg = QwenTextConfig(
        vocab_size=require_int(q_raw, "vocab_size", minimum=151665, maximum=524288),
        hidden_size=q_hidden,
        intermediate_size=require_int(q_raw, "intermediate_size", minimum=16, maximum=65536),
        num_hidden_layers=q_num_layers,
        num_attention_heads=q_heads,
        num_key_value_heads=q_kv_heads,
        head_dim=q_head_dim,
        rms_norm_eps=require_float(
            q_raw, "rms_norm_eps", default=1e-5, positive=True, maximum=1e-2
        ),
        rope_theta=eff_qwen_theta,
        mrope_section=(mrope_sec[0], mrope_sec[1], mrope_sec[2]),
        tie_word_embeddings=require_bool(q_raw, "tie_word_embeddings", default=False),
        pad_token_id=151643,
        eos_token_id=require_int(q_raw, "eos_token_id", default=151645, minimum=0),
    )

    # 2. CLIPTextModel text_encoder_2 config
    c_raw = read_strict_json(model_dir / "text_encoder_2" / "config.json")
    _reject_unsafe_component_config(c_raw, "text_encoder_2/config.json")
    if c_raw.get("model_type") != "clip_text_model" or c_raw.get("architectures") != [
        "CLIPTextModel"
    ]:
        raise ValueError("text_encoder_2/config.json must declare CLIPTextModel")
    if c_raw.get("hidden_act", "quick_gelu") != "quick_gelu":
        raise ValueError("CLIPTextModel requires hidden_act='quick_gelu'")
    c_hidden = require_int(c_raw, "hidden_size", default=512, minimum=16, maximum=8192)
    c_heads = require_int(c_raw, "num_attention_heads", default=8, minimum=1, maximum=128)
    if c_hidden % c_heads != 0:
        raise ValueError("CLIP hidden_size must be divisible by num_attention_heads")
    c_max_pos = require_int(
        c_raw,
        "max_position_embeddings",
        default=CLIP_SEQ_LEN,
        minimum=CLIP_SEQ_LEN,
        maximum=CLIP_SEQ_LEN,
    )
    c_vocab = require_int(c_raw, "vocab_size", default=49408, minimum=260, maximum=262144)
    c_eos = require_int(c_raw, "eos_token_id", default=2, minimum=0, maximum=c_vocab - 1)
    if c_eos not in (2, c_vocab - 1):
        raise ValueError(f"Unsupported CLIP eos_token_id={c_eos}")
    clip_cfg = ClipTextConfig(
        vocab_size=c_vocab,
        hidden_size=c_hidden,
        intermediate_size=require_int(
            c_raw, "intermediate_size", default=2048, minimum=16, maximum=32768
        ),
        num_hidden_layers=require_int(
            c_raw, "num_hidden_layers", default=12, minimum=1, maximum=64
        ),
        num_attention_heads=c_heads,
        head_dim=c_hidden // c_heads,
        max_position_embeddings=c_max_pos,
        layer_norm_eps=require_float(
            c_raw, "layer_norm_eps", default=1e-5, positive=True, maximum=1e-2
        ),
        bos_token_id=require_int(c_raw, "bos_token_id", default=0, minimum=0, maximum=c_vocab - 1),
        eos_token_id=c_eos,
        pad_token_id=require_int(c_raw, "pad_token_id", default=1, minimum=0, maximum=c_vocab - 1),
    )

    # 3. Scheduler + Kandinsky6Transformer3DModel config
    s_raw = read_strict_json(model_dir / "scheduler" / "scheduler_config.json")
    if s_raw.get("_class_name") != "PiflowScheduler":
        raise ValueError(f"Expected PiflowScheduler, got {s_raw.get('_class_name')!r}")
    for unsupported_flag in (
        "invert_sigmas",
        "stochastic_sampling",
        "use_beta_sigmas",
        "use_dynamic_shifting",
        "use_exponential_sigmas",
        "use_karras_sigmas",
    ):
        if require_bool(s_raw, unsupported_flag, default=False) is not False:
            raise ValueError(f"Unsupported PiflowScheduler option {unsupported_flag}=true")
    if s_raw.get("shift_terminal") is not None or s_raw.get("nfe") is not None:
        raise ValueError("Unsupported PiflowScheduler shift_terminal or nfe")
    sched_cfg = PiflowConfig(
        num_train_timesteps=require_int(
            s_raw, "num_train_timesteps", default=1000, minimum=1, maximum=100000
        ),
        shift=require_float(s_raw, "shift", default=5.0, minimum=0.5, maximum=1000.0),
        n_grid=require_int(s_raw, "n_grid", default=10, minimum=2, maximum=64),
        eps=require_float(s_raw, "eps", default=1e-6, minimum=1e-6, maximum=0.5),
        final_step_size_scale=require_float(
            s_raw, "final_step_size_scale", default=0.5, minimum=1e-6, maximum=1.0
        ),
        num_policy_substeps=require_int(
            s_raw, "num_policy_substeps", default=128, minimum=1, maximum=4096
        ),
    )

    # Validate default PiFlow schedule (`n_grid` steps and 1 step) in exact IEEE FP32 before building.
    sh_f = np.float32(sched_cfg.shift)
    eps_f = np.float32(sched_cfg.eps)
    fscale_f = np.float32(sched_cfg.final_step_size_scale)
    ntrain_f = np.float32(sched_cfg.num_train_timesteps)
    one_f = np.float32(1.0)
    for test_steps in (1, sched_cfg.n_grid):
        denom_f = np.float32(test_steps - 1) + fscale_f
        if not (denom_f > 0 and np.isfinite(one_f / denom_f)):
            raise ValueError("Invalid PiflowScheduler schedule denominator in FP32")
        seg_f = one_f / denom_f
        prev_raw = np.float32(2.0)
        prev_sigma = np.float32(2.0)
        for s_idx in range(test_steps):
            raw_cur = one_f if s_idx == 0 else (one_f - np.float32(s_idx) * seg_f)
            sigma_f = (sh_f * raw_cur) / (sh_f * raw_cur + (one_f - raw_cur))
            ts_f = sigma_f * ntrain_f
            unw_f = sigma_f / (sigma_f + sh_f * (one_f - sigma_f))
            if not (
                np.isfinite(raw_cur)
                and raw_cur > eps_f
                and np.isfinite(sigma_f)
                and np.float32(0.0) < sigma_f <= one_f
                and np.isfinite(ts_f)
                and np.isfinite(unw_f)
                and raw_cur < prev_raw
                and sigma_f < prev_sigma
            ):
                raise ValueError("Invalid PiflowScheduler schedule parameters in FP32")
            prev_raw = raw_cur
            prev_sigma = sigma_f

    t_raw = read_strict_json(model_dir / "transformer" / "config.json")
    tr_cfg = _parse_transformer_config(
        t_raw,
        n_grid=sched_cfg.n_grid,
        qwen_hidden_size=qwen_cfg.hidden_size,
        clip_hidden_size=clip_cfg.hidden_size,
    )

    # 4. AutoencoderKLHunyuanVideo config
    v_raw = read_strict_json(model_dir / "vae" / "config.json")
    _reject_unsafe_component_config(v_raw, "vae/config.json")
    if v_raw.get("_class_name") != "AutoencoderKLHunyuanVideo":
        raise ValueError("vae/config.json must declare AutoencoderKLHunyuanVideo")
    if v_raw.get("act_fn", "silu") != "silu":
        raise ValueError("HunyuanVideo VAE requires act_fn='silu'")
    v_blocks = require_int_tuple(
        v_raw, "block_out_channels", default=(128, 256, 512, 512), minimum=16
    )
    if len(v_blocks) < 3:
        raise ValueError("HunyuanVideo VAE requires at least 3 block_out_channels stages")
    down_types = v_raw.get("down_block_types", ["HunyuanVideoDownBlock3D"] * 4)
    up_types = v_raw.get("up_block_types", ["HunyuanVideoUpBlock3D"] * 4)
    if down_types != ["HunyuanVideoDownBlock3D"] * len(v_blocks) or up_types != [
        "HunyuanVideoUpBlock3D"
    ] * len(v_blocks):
        raise ValueError("Unsupported HunyuanVideo VAE block types")
    norm_groups = require_int(v_raw, "norm_num_groups", default=32, minimum=1, maximum=256)
    if any(ch % norm_groups != 0 for ch in v_blocks):
        raise ValueError(
            "Every HunyuanVideo VAE block_out_channels entry must be divisible by norm_num_groups"
        )
    spatial_comp = require_int(v_raw, "spatial_compression_ratio", default=8, minimum=2, maximum=64)
    temporal_comp = require_int(
        v_raw, "temporal_compression_ratio", default=4, minimum=4, maximum=4
    )
    if (spatial_comp & (spatial_comp - 1)) != 0 or int(math.log2(spatial_comp)) > len(v_blocks):
        raise ValueError(f"Unsupported HunyuanVideo VAE spatial_compression_ratio={spatial_comp}")
    v_latent = require_int(v_raw, "latent_channels", default=16, minimum=1, maximum=256)
    if v_latent != tr_cfg.in_visual_dim:
        raise ValueError(
            f"VAE latent_channels={v_latent} != transformer in_visual_dim={tr_cfg.in_visual_dim}"
        )
    vae_cfg = VideoVaeConfig(
        in_channels=require_int(v_raw, "in_channels", default=3, minimum=3, maximum=3),
        out_channels=require_int(v_raw, "out_channels", default=3, minimum=3, maximum=3),
        latent_channels=v_latent,
        block_out_channels=v_blocks,
        layers_per_block=require_int(v_raw, "layers_per_block", default=2, minimum=1, maximum=8),
        norm_num_groups=norm_groups,
        scaling_factor=require_float(
            v_raw, "scaling_factor", default=0.476986, minimum=1e-4, maximum=1e4
        ),
        spatial_compression_ratio=spatial_comp,
        temporal_compression_ratio=temporal_comp,
        mid_block_add_attention=require_bool(v_raw, "mid_block_add_attention", default=True),
    )

    # 5. MMAudioVAE & MMAudioVocoder configs
    a_raw = read_strict_json(model_dir / "audio_vae" / "config.json")
    _reject_unsafe_component_config(a_raw, "audio_vae/config.json")
    if a_raw.get("_class_name") != "MMAudioVAE":
        raise ValueError("audio_vae/config.json must declare MMAudioVAE")
    a_latent = require_int(a_raw, "latent_channels", default=40, minimum=1, maximum=256)
    if a_latent != tr_cfg.in_audio_dim:
        raise ValueError(
            f"audio_vae latent_channels={a_latent} != transformer in_audio_dim={tr_cfg.in_audio_dim}"
        )
    audio_vae_cfg = AudioVaeConfig(
        mel_bins=require_int(a_raw, "mel_bins", default=128, minimum=8, maximum=512),
        latent_channels=a_latent,
        hidden_channels=require_int(a_raw, "hidden_channels", default=512, minimum=8, maximum=4096),
        channel_multipliers=require_int_tuple(
            a_raw, "channel_multipliers", default=(1, 2, 4), minimum=1
        ),
        layers_per_block=require_int(a_raw, "layers_per_block", default=2, minimum=1, maximum=8),
        sample_rate=require_int(a_raw, "sample_rate", default=44100, minimum=8000, maximum=192000),
        hop_length=require_int(a_raw, "hop_length", default=512, minimum=4, maximum=8192),
        scaling_factor=require_float(
            a_raw, "scaling_factor", default=0.417, minimum=1e-4, maximum=1e4
        ),
    )
    if len(audio_vae_cfg.channel_multipliers) < 2:
        raise ValueError("MMAudioVAE requires at least 2 channel_multipliers levels")
    if (
        "downsample_factor" in a_raw
        and require_int(a_raw, "downsample_factor") != audio_vae_cfg.latent_hop_length
    ):
        raise ValueError("audio_vae downsample_factor disagrees with 2 * hop_length")

    voc_raw = read_strict_json(model_dir / "vocoder" / "config.json")
    _reject_unsafe_component_config(voc_raw, "vocoder/config.json")
    if voc_raw.get("_class_name") != "MMAudioVocoder":
        raise ValueError("vocoder/config.json must declare MMAudioVocoder")
    up_rates = require_int_tuple(voc_raw, "upsample_rates", default=(8, 4, 2, 2, 2, 2), minimum=2)
    if len(up_rates) > 16 or any(r > 64 for r in up_rates):
        raise ValueError("vocoder upsample_rates exceed supported stage/rate bounds")
    up_kernels = require_int_tuple(
        voc_raw, "upsample_kernel_sizes", default=(16, 8, 4, 4, 4, 4), minimum=2
    )
    if len(up_rates) != len(up_kernels):
        raise ValueError("vocoder upsample_rates and upsample_kernel_sizes must have equal length")
    for r, k in zip(up_rates, up_kernels, strict=True):
        if (k - r) % 2 != 0 or k < r:
            raise ValueError(f"vocoder upsample kernel {k} incompatible with rate {r}")
    if math.prod(up_rates) != audio_vae_cfg.hop_length:
        raise ValueError(
            f"Product of vocoder upsample_rates ({math.prod(up_rates)}) != audio_vae hop_length ({audio_vae_cfg.hop_length})"
        )
    up_init = require_int(
        voc_raw, "upsample_initial_channel", default=1536, minimum=32, maximum=8192
    )
    if up_init % (1 << len(up_rates)) != 0:
        raise ValueError(
            "vocoder upsample_initial_channel must be divisible by 2**len(upsample_rates)"
        )
    rb_kernels = require_int_tuple(voc_raw, "resblock_kernel_sizes", default=(3, 7, 11), minimum=1)
    if any(k % 2 == 0 or k > 65 for k in rb_kernels):
        raise ValueError("vocoder resblock_kernel_sizes must all be odd integers in [1, 65]")
    raw_dils = voc_raw.get("resblock_dilation_sizes", [[1, 3, 5], [1, 3, 5], [1, 3, 5]])
    if not isinstance(raw_dils, list) or len(raw_dils) != len(rb_kernels):
        raise ValueError("vocoder resblock_dilation_sizes length must match resblock_kernel_sizes")
    dils: list[tuple[int, ...]] = []
    for entry in raw_dils:
        if (
            not isinstance(entry, list)
            or not entry
            or len(entry) > 16
            or any(type(d) is not int or d < 1 or d > 64 for d in entry)
        ):
            raise ValueError(
                "vocoder resblock_dilation_sizes entries must be integer lists in [1, 64]"
            )
        dils.append(tuple(entry))
    voc_cfg = VocoderConfig(
        num_mels=require_int(voc_raw, "num_mels", default=128, minimum=8, maximum=512),
        upsample_initial_channel=up_init,
        upsample_rates=up_rates,
        upsample_kernel_sizes=up_kernels,
        resblock_kernel_sizes=rb_kernels,
        resblock_dilation_sizes=tuple(dils),
    )
    if voc_cfg.num_mels != audio_vae_cfg.mel_bins:
        raise ValueError("vocoder num_mels does not match audio_vae mel_bins")

    # 6. Validate both tokenizers
    qwen_tok_bytes = _validate_qwen_tokenizer(model_dir, qwen_cfg.vocab_size)
    clip_tok_bytes = _validate_clip_tokenizer(
        model_dir, clip_cfg.vocab_size, clip_cfg.max_position_embeddings
    )

    # 7. Open and header-validate every safetensors component before any TensorRT build
    stores = {
        name: SafetensorsStore(model_dir / name)
        for name in ("text_encoder", "text_encoder_2", "transformer", "vae", "audio_vae", "vocoder")
    }
    ckpt = Kandinsky6Checkpoint(
        root=model_dir,
        qwen=qwen_cfg,
        clip=clip_cfg,
        transformer=tr_cfg,
        vae=vae_cfg,
        audio_vae=audio_vae_cfg,
        vocoder=voc_cfg,
        scheduler=sched_cfg,
    )
    validate_all_tensor_headers(ckpt, stores)
    return ckpt, stores, qwen_tok_bytes, clip_tok_bytes


def validate_all_tensor_headers(
    ckpt: Kandinsky6Checkpoint, stores: dict[str, SafetensorsStore]
) -> None:
    # Qwen2.5-VL text_encoder
    qs = stores["text_encoder"]
    q = ckpt.qwen
    qs.require("model.embed_tokens.weight", (q.vocab_size, q.hidden_size))
    qs.require("model.norm.weight", (q.hidden_size,))
    kv_dim = q.num_key_value_heads * q.head_dim
    for i in range(q.num_hidden_layers):
        p = f"model.layers.{i}"
        qs.require(f"{p}.input_layernorm.weight", (q.hidden_size,))
        qs.require(f"{p}.post_attention_layernorm.weight", (q.hidden_size,))
        qs.require(f"{p}.self_attn.q_proj.weight", (q.hidden_size, q.hidden_size))
        qs.require(f"{p}.self_attn.q_proj.bias", (q.hidden_size,))
        qs.require(f"{p}.self_attn.k_proj.weight", (kv_dim, q.hidden_size))
        qs.require(f"{p}.self_attn.k_proj.bias", (kv_dim,))
        qs.require(f"{p}.self_attn.v_proj.weight", (kv_dim, q.hidden_size))
        qs.require(f"{p}.self_attn.v_proj.bias", (kv_dim,))
        qs.require(f"{p}.self_attn.o_proj.weight", (q.hidden_size, q.hidden_size))
        qs.require(f"{p}.mlp.gate_proj.weight", (q.intermediate_size, q.hidden_size))
        qs.require(f"{p}.mlp.up_proj.weight", (q.intermediate_size, q.hidden_size))
        qs.require(f"{p}.mlp.down_proj.weight", (q.hidden_size, q.intermediate_size))

    def _is_canonical_index(idx_str: str, limit: int) -> bool:
        return (
            bool(idx_str)
            and idx_str.isascii()
            and idx_str.isdigit()
            and str(int(idx_str)) == idx_str
            and int(idx_str) < limit
        )

    for k_name in qs.headers:
        if k_name.startswith("model.layers."):
            idx_str = k_name.split(".", 3)[2]
            if not _is_canonical_index(idx_str, q.num_hidden_layers):
                raise ValueError(
                    f"Unexpected Qwen layer tensor outside num_hidden_layers: {k_name}"
                )

    # CLIPTextModel text_encoder_2
    cs = stores["text_encoder_2"]
    c = ckpt.clip
    cpfx = "text_model." if "text_model.embeddings.token_embedding.weight" in cs.headers else ""
    cs.require(f"{cpfx}embeddings.token_embedding.weight", (c.vocab_size, c.hidden_size))
    cs.require(
        f"{cpfx}embeddings.position_embedding.weight", (c.max_position_embeddings, c.hidden_size)
    )
    cs.require(f"{cpfx}final_layer_norm.weight", (c.hidden_size,))
    cs.require(f"{cpfx}final_layer_norm.bias", (c.hidden_size,))
    for i in range(c.num_hidden_layers):
        p = f"{cpfx}encoder.layers.{i}"
        for ln in ("layer_norm1", "layer_norm2"):
            cs.require(f"{p}.{ln}.weight", (c.hidden_size,))
            cs.require(f"{p}.{ln}.bias", (c.hidden_size,))
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            cs.require(f"{p}.self_attn.{proj}.weight", (c.hidden_size, c.hidden_size))
            cs.require(f"{p}.self_attn.{proj}.bias", (c.hidden_size,))
        cs.require(f"{p}.mlp.fc1.weight", (c.intermediate_size, c.hidden_size))
        cs.require(f"{p}.mlp.fc1.bias", (c.intermediate_size,))
        cs.require(f"{p}.mlp.fc2.weight", (c.hidden_size, c.intermediate_size))
        cs.require(f"{p}.mlp.fc2.bias", (c.hidden_size,))
    c_layer_prefix = f"{cpfx}encoder.layers."
    for k_name in cs.headers:
        if k_name.startswith(c_layer_prefix):
            idx_str = k_name[len(c_layer_prefix) :].split(".", 1)[0]
            if not _is_canonical_index(idx_str, c.num_hidden_layers):
                raise ValueError(
                    f"Unexpected CLIP layer tensor outside num_hidden_layers: {k_name}"
                )

    # Kandinsky6Transformer3DModel
    ts = stores["transformer"]
    t = ckpt.transformer
    patch_vol = math.prod(t.patch_size)
    ts.require(
        "visual_embeddings.in_layer.weight", (t.model_dim, patch_vol * t.visual_input_channels)
    )
    ts.require("visual_embeddings.in_layer.bias", (t.model_dim,))
    ts.require(
        "visual_token_type_embeddings.weight", (t.visual_token_type_num_embeddings, t.model_dim)
    )
    ts.require("audio_embeddings.in_layer.weight", (t.model_dim_a, t.in_audio_dim))
    ts.require("audio_embeddings.in_layer.bias", (t.model_dim_a,))
    ts.require("audio_embeddings.norm.weight", (t.model_dim_a,))
    ts.require("audio_embeddings.norm.bias", (t.model_dim_a,))
    ts.require("out_layer.modulation.out_layer.weight", (2 * t.model_dim, t.time_dim))
    ts.require("out_layer.modulation.out_layer.bias", (2 * t.model_dim,))
    ts.require("out_layer.out_layer.weight", (patch_vol * t.out_visual_dim, t.model_dim))
    ts.require("out_layer.out_layer.bias", (patch_vol * t.out_visual_dim,))
    ts.require("audio_out_layer.modulation.out_layer.weight", (2 * t.model_dim_a, t.time_dim_a))
    ts.require("audio_out_layer.modulation.out_layer.bias", (2 * t.model_dim_a,))
    ts.require("audio_out_layer.out_layer.weight", (t.out_audio_dim, t.model_dim_a))
    ts.require("audio_out_layer.out_layer.bias", (t.out_audio_dim,))

    def req_k6_attn(prefix: str, q_dim: int, kv_d: int, h_dim: int) -> None:
        ts.require(f"{prefix}.to_query.weight", (q_dim, q_dim))
        ts.require(f"{prefix}.to_query.bias", (q_dim,))
        ts.require(f"{prefix}.to_key.weight", (q_dim, kv_d))
        ts.require(f"{prefix}.to_key.bias", (q_dim,))
        ts.require(f"{prefix}.to_value.weight", (q_dim, kv_d))
        ts.require(f"{prefix}.to_value.bias", (q_dim,))
        ts.require(f"{prefix}.query_norm.weight", (h_dim,))
        ts.require(f"{prefix}.key_norm.weight", (h_dim,))
        ts.require(f"{prefix}.out_layer.weight", (q_dim, q_dim))
        ts.require(f"{prefix}.out_layer.bias", (q_dim,))

    for branch, md, td, fd, hd in (
        ("video", t.model_dim, t.time_dim, t.ff_dim, t.head_dim),
        ("audio", t.model_dim_a, t.time_dim_a, t.ff_dim_a, t.head_dim_a),
    ):
        ts.require(f"{branch}_time_embeddings.timestep_embedder.linear_1.weight", (td, md))
        ts.require(f"{branch}_time_embeddings.timestep_embedder.linear_1.bias", (td,))
        ts.require(f"{branch}_time_embeddings.timestep_embedder.linear_2.weight", (td, td))
        ts.require(f"{branch}_time_embeddings.timestep_embedder.linear_2.bias", (td,))
        ts.require(f"{branch}_text_embeddings.in_layer.weight", (md, t.in_text_dim))
        ts.require(f"{branch}_text_embeddings.in_layer.bias", (md,))
        ts.require(f"{branch}_text_embeddings.norm.weight", (md,))
        ts.require(f"{branch}_text_embeddings.norm.bias", (md,))
        ts.require(f"{branch}_pooled_text_embeddings.in_layer.weight", (td, t.in_text_dim2))
        ts.require(f"{branch}_pooled_text_embeddings.in_layer.bias", (td,))
        ts.require(f"{branch}_pooled_text_embeddings.norm.weight", (td,))
        ts.require(f"{branch}_pooled_text_embeddings.norm.bias", (td,))
        for i in range(t.num_text_blocks):
            bp = f"{branch}_text_transformer_blocks.{i}"
            ts.require(f"{bp}.text_modulation.out_layer.weight", (6 * md, td))
            ts.require(f"{bp}.text_modulation.out_layer.bias", (6 * md,))
            req_k6_attn(f"{bp}.attn", md, md, hd)
            ts.require(f"{bp}.feed_forward.net.0.proj.weight", (fd, md))
            ts.require(f"{bp}.feed_forward.net.2.weight", (md, fd))

    va_mod_out = (2 * t.model_dim + t.model_dim_a) if t.cross_gates else (3 * t.model_dim)
    av_mod_out = (2 * t.model_dim_a + t.model_dim) if t.cross_gates else (3 * t.model_dim_a)
    for i in range(t.num_visual_blocks):
        bp = f"visual_transformer_blocks.{i}"
        for sub, md, td, fd, hd in (
            ("video_dec_block", t.model_dim, t.time_dim, t.ff_dim, t.head_dim),
            ("audio_dec_block", t.model_dim_a, t.time_dim_a, t.ff_dim_a, t.head_dim_a),
        ):
            ts.require(f"{bp}.{sub}.visual_modulation.out_layer.weight", (9 * md, td))
            ts.require(f"{bp}.{sub}.visual_modulation.out_layer.bias", (9 * md,))
            req_k6_attn(f"{bp}.{sub}.self_attention", md, md, hd)
            req_k6_attn(f"{bp}.{sub}.cross_attention", md, md, hd)
            ts.require(f"{bp}.{sub}.feed_forward.net.0.proj.weight", (fd, md))
            ts.require(f"{bp}.{sub}.feed_forward.net.2.weight", (md, fd))
        req_k6_attn(f"{bp}.va_cross_attention", t.model_dim, t.model_dim_a, t.head_dim)
        req_k6_attn(f"{bp}.av_cross_attention", t.model_dim_a, t.model_dim, t.head_dim_a)
        ts.require(f"{bp}.va_modulation.out_layer.weight", (va_mod_out, t.time_dim))
        ts.require(f"{bp}.va_modulation.out_layer.bias", (va_mod_out,))
        ts.require(f"{bp}.av_modulation.out_layer.weight", (av_mod_out, t.time_dim_a))
        ts.require(f"{bp}.av_modulation.out_layer.bias", (av_mod_out,))
    for k_name in ts.headers:
        for blk_pfx, blk_lim in (
            ("video_text_transformer_blocks.", t.num_text_blocks),
            ("audio_text_transformer_blocks.", t.num_text_blocks),
            ("visual_transformer_blocks.", t.num_visual_blocks),
        ):
            if k_name.startswith(blk_pfx):
                idx_str = k_name[len(blk_pfx) :].split(".", 1)[0]
                if not _is_canonical_index(idx_str, blk_lim):
                    raise ValueError(
                        f"Unexpected DiT block tensor outside declared count: {k_name}"
                    )

    # HunyuanVideo VAE
    vs = stores["vae"]
    v = ckpt.vae
    vs.require("quant_conv.weight", (2 * v.latent_channels, 2 * v.latent_channels, 1, 1, 1))
    vs.require("quant_conv.bias", (2 * v.latent_channels,))
    vs.require("post_quant_conv.weight", (v.latent_channels, v.latent_channels, 1, 1, 1))
    vs.require("post_quant_conv.bias", (v.latent_channels,))

    def req_hv_resnet(pfx: str, ic: int, oc: int) -> None:
        vs.require(f"{pfx}.norm1.weight", (ic,))
        vs.require(f"{pfx}.norm1.bias", (ic,))
        vs.require(f"{pfx}.conv1.conv.weight", (oc, ic, 3, 3, 3))
        vs.require(f"{pfx}.conv1.conv.bias", (oc,))
        vs.require(f"{pfx}.norm2.weight", (oc,))
        vs.require(f"{pfx}.norm2.bias", (oc,))
        vs.require(f"{pfx}.conv2.conv.weight", (oc, oc, 3, 3, 3))
        vs.require(f"{pfx}.conv2.conv.bias", (oc,))
        if ic != oc:
            vs.require(f"{pfx}.conv_shortcut.conv.weight", (oc, ic, 1, 1, 1))
            vs.require(f"{pfx}.conv_shortcut.conv.bias", (oc,))
        elif (
            f"{pfx}.conv_shortcut.conv.weight" in vs.headers
            or f"{pfx}.conv_shortcut.conv.bias" in vs.headers
        ):
            raise ValueError(
                f"Unexpected shortcut weights on equal-channel VAE block {pfx} ({ic} == {oc})"
            )

    def req_hv_mid(pfx: str, ch: int) -> None:
        req_hv_resnet(f"{pfx}.resnets.0", ch, ch)
        if v.mid_block_add_attention:
            vs.require(f"{pfx}.attentions.0.group_norm.weight", (ch,))
            vs.require(f"{pfx}.attentions.0.group_norm.bias", (ch,))
            for proj in ("to_q", "to_k", "to_v", "to_out.0"):
                vs.require(f"{pfx}.attentions.0.{proj}.weight", (ch, ch))
                vs.require(f"{pfx}.attentions.0.{proj}.bias", (ch,))
        req_hv_resnet(f"{pfx}.resnets.1", ch, ch)

    vs.require("encoder.conv_in.conv.weight", (v.block_out_channels[0], v.in_channels, 3, 3, 3))
    vs.require("encoder.conv_in.conv.bias", (v.block_out_channels[0],))
    num_sp = int(math.log2(v.spatial_compression_ratio))
    num_tm = int(math.log2(v.temporal_compression_ratio))
    prev_c = v.block_out_channels[0]
    for idx, oc in enumerate(v.block_out_channels):
        for r in range(v.layers_per_block):
            req_hv_resnet(f"encoder.down_blocks.{idx}.resnets.{r}", prev_c if r == 0 else oc, oc)
        add_sp = idx < num_sp
        add_tm = (
            idx >= (len(v.block_out_channels) - 1 - num_tm) and idx != len(v.block_out_channels) - 1
        )
        if add_sp or add_tm:
            vs.require(
                f"encoder.down_blocks.{idx}.downsamplers.0.conv.conv.weight", (oc, oc, 3, 3, 3)
            )
            vs.require(f"encoder.down_blocks.{idx}.downsamplers.0.conv.conv.bias", (oc,))
        prev_c = oc
    req_hv_mid("encoder.mid_block", v.block_out_channels[-1])
    vs.require("encoder.conv_norm_out.weight", (v.block_out_channels[-1],))
    vs.require("encoder.conv_norm_out.bias", (v.block_out_channels[-1],))
    vs.require(
        "encoder.conv_out.conv.weight", (2 * v.latent_channels, v.block_out_channels[-1], 3, 3, 3)
    )
    vs.require("encoder.conv_out.conv.bias", (2 * v.latent_channels,))

    rev_blocks = list(reversed(v.block_out_channels))
    vs.require("decoder.conv_in.conv.weight", (rev_blocks[0], v.latent_channels, 3, 3, 3))
    vs.require("decoder.conv_in.conv.bias", (rev_blocks[0],))
    req_hv_mid("decoder.mid_block", rev_blocks[0])
    prev_c = rev_blocks[0]
    for idx, oc in enumerate(rev_blocks):
        for r in range(v.layers_per_block + 1):
            req_hv_resnet(f"decoder.up_blocks.{idx}.resnets.{r}", prev_c if r == 0 else oc, oc)
        add_sp = idx < num_sp
        add_tm = (
            idx >= (len(v.block_out_channels) - 1 - num_tm) and idx != len(v.block_out_channels) - 1
        )
        if add_sp or add_tm:
            vs.require(f"decoder.up_blocks.{idx}.upsamplers.0.conv.conv.weight", (oc, oc, 3, 3, 3))
            vs.require(f"decoder.up_blocks.{idx}.upsamplers.0.conv.conv.bias", (oc,))
        prev_c = oc
    vs.require("decoder.conv_norm_out.weight", (v.block_out_channels[0],))
    vs.require("decoder.conv_norm_out.bias", (v.block_out_channels[0],))
    vs.require("decoder.conv_out.conv.weight", (v.out_channels, v.block_out_channels[0], 3, 3, 3))
    vs.require("decoder.conv_out.conv.bias", (v.out_channels,))

    # MMAudioVAE decoder
    aus = stores["audio_vae"]
    au = ckpt.audio_vae
    aus.require("vae.data_mean", (1, au.mel_bins, 1))
    aus.require("vae.data_std", (1, au.mel_bins, 1))
    top_ch = au.hidden_channels * au.channel_multipliers[-1]
    aus.require("vae.decoder.conv_in.weight", (top_ch, au.latent_channels, 3))
    for blk_name in ("block_1", "block_2"):
        aus.require(f"vae.decoder.mid.{blk_name}.conv1.weight", (top_ch, top_ch, 3))
        aus.require(f"vae.decoder.mid.{blk_name}.conv2.weight", (top_ch, top_ch, 3))
        if f"vae.decoder.mid.{blk_name}.nin_shortcut.weight" in aus.headers:
            raise ValueError(f"Unexpected nin_shortcut in middle audio VAE block {blk_name}")
    aus.require("vae.decoder.mid.attn_1.qkv.weight", (3 * top_ch, top_ch, 1))
    aus.require("vae.decoder.mid.attn_1.proj_out.weight", (top_ch, top_ch, 1))
    blk_in = top_ch
    for level in reversed(range(len(au.channel_multipliers))):
        blk_out = au.hidden_channels * au.channel_multipliers[level]
        for r in range(au.layers_per_block + 1):
            ic = blk_in if r == 0 else blk_out
            aus.require(f"vae.decoder.up.{level}.block.{r}.conv1.weight", (blk_out, ic, 3))
            aus.require(f"vae.decoder.up.{level}.block.{r}.conv2.weight", (blk_out, blk_out, 3))
            if ic != blk_out:
                aus.require(
                    f"vae.decoder.up.{level}.block.{r}.nin_shortcut.weight", (blk_out, ic, 1)
                )
            elif f"vae.decoder.up.{level}.block.{r}.nin_shortcut.weight" in aus.headers:
                raise ValueError(
                    f"Unexpected nin_shortcut on equal-channel audio VAE block up.{level}.block.{r}"
                )
        blk_in = blk_out
        if level == 1:
            aus.require("vae.decoder.up.1.upsample.conv.weight", (blk_in, blk_in, 3))
    aus.require("vae.decoder.conv_out.weight", (au.mel_bins, blk_in, 3))
    aus.require("vae.decoder.learnable_gain", ())

    # MMAudioVocoder
    vos = stores["vocoder"]
    vo = ckpt.vocoder
    vos.require("conv_pre.weight", (vo.upsample_initial_channel, vo.num_mels, 7))
    vos.require("conv_pre.bias", (vo.upsample_initial_channel,))
    ch = vo.upsample_initial_channel
    for stg, (rate, ksz) in enumerate(
        zip(vo.upsample_rates, vo.upsample_kernel_sizes, strict=True)
    ):
        vos.require(f"ups.{stg}.0.weight", (ch, ch // 2, ksz))
        vos.require(f"ups.{stg}.0.bias", (ch // 2,))
        ch //= 2
        for b_idx, (bk, bdils) in enumerate(
            zip(vo.resblock_kernel_sizes, vo.resblock_dilation_sizes, strict=True)
        ):
            rp = f"resblocks.{stg * len(vo.resblock_kernel_sizes) + b_idx}"
            for d_idx in range(len(bdils)):
                vos.require(f"{rp}.convs1.{d_idx}.weight", (ch, ch, bk))
                vos.require(f"{rp}.convs1.{d_idx}.bias", (ch,))
                vos.require(f"{rp}.convs2.{d_idx}.weight", (ch, ch, bk))
                vos.require(f"{rp}.convs2.{d_idx}.bias", (ch,))
                for a_idx in (2 * d_idx, 2 * d_idx + 1):
                    vos.require(f"{rp}.activations.{a_idx}.act.alpha", (ch,))
                    vos.require(f"{rp}.activations.{a_idx}.act.beta", (ch,))
                    vos.require(f"{rp}.activations.{a_idx}.upsample.filter", (1, 1, 12))
                    vos.require(f"{rp}.activations.{a_idx}.downsample.lowpass.filter", (1, 1, 12))
    vos.require("activation_post.act.alpha", (ch,))
    vos.require("activation_post.act.beta", (ch,))
    vos.require("activation_post.upsample.filter", (1, 1, 12))
    vos.require("activation_post.downsample.lowpass.filter", (1, 1, 12))
    vos.require("conv_post.weight", (1, ch, 7))
