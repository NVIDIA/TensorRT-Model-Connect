# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Published Qianfan-OCR checkpoint layout and validated build metadata."""

from __future__ import annotations

import json
import math
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tokenizers import Tokenizer

IMAGE_TOKENS = ("<img>", "<IMG_CONTEXT>", "</img>")
_F32_MAX = 3.4028234663852886e38
_F32_MIN_NORMAL = 1.1754943508222875e-38
_SPLIT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_hidden_layers: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float


@dataclass(frozen=True)
class VisionConfig:
    image_size: int
    patch_size: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_hidden_layers: int
    layer_norm_eps: float

    @property
    def image_tokens(self) -> int:
        return (self.image_size // self.patch_size // 2) ** 2


@dataclass(frozen=True)
class ImageConfig:
    min_tiles: int
    max_tiles: int
    mean: tuple[float, ...]
    std: tuple[float, ...]


@dataclass(frozen=True)
class QianfanOcrConfig:
    text: TextConfig
    vision: VisionConfig
    image: ImageConfig
    image_token_id: int
    eos_token_ids: tuple[int, ...]


def _require(condition: bool, name: str) -> None:
    if not condition:
        raise ValueError(f"qianfan_ocr checkpoint has unsupported or invalid {name}")


def _integer(data: dict, key: str, minimum: int = 1) -> int:
    value = data.get(key)
    _require(type(value) is int and minimum <= value < 2**31, key)
    return value


def _finite(value: object) -> bool:
    return type(value) in (float, int) and abs(value) <= _F32_MAX and math.isfinite(value)


def _positive(data: dict, key: str) -> float:
    value = data.get(key)
    _require(_finite(value) and value >= _F32_MIN_NORMAL, key)
    return value


def _bounded(data: dict, key: str, maximum: int) -> int:
    value = _integer(data, key)
    _require(value <= maximum, key)
    return value


def _channels(data: dict, key: str) -> tuple[float, ...]:
    values = data.get(key)
    _require(isinstance(values, list) and len(values) == 3 and all(_finite(x) for x in values), key)
    rounded = np.asarray(values, dtype=np.float32)
    _require(bool(np.all(np.abs(rounded) < np.float32(_F32_MAX) / np.float32(255))), key)
    _require(key != "image_std" or bool(np.all(rounded >= np.float32(_F32_MIN_NORMAL))), key)
    return tuple(values)


def parse_config(model: dict, image: dict, processor: dict, generation: dict) -> QianfanOcrConfig:
    _require(model.get("model_type") == "qianfan_ocr", "model_type")
    _require(model.get("architectures") == ["QianfanOCRForConditionalGeneration"], "architectures")
    _require(model.get("downsample_ratio") == 0.5, "downsample_ratio")
    _require(model.get("ps_version", "v2") == "v2", "ps_version")
    for key in ("select_layer", "vision_feature_layer"):
        layer = model.get(key, -1)
        _require(type(layer) is int and layer == -1, key)
    _require(model.get("vision_feature_select_strategy", "default") == "default",
             "vision_feature_select_strategy")
    _require(model.get("tie_word_embeddings", False) is False, "tie_word_embeddings")

    t, v = model.get("text_config"), model.get("vision_config")
    _require(isinstance(t, dict) and isinstance(v, dict), "text_config or vision_config")
    _require(t.get("model_type") == "qwen3", "text_config.model_type")
    _require(t.get("hidden_act", "silu") == "silu", "text_config.hidden_act")
    _require(t.get("attention_bias", False) is False, "attention_bias")
    _require(t.get("rope_scaling") is None and t.get("rope_parameters") is None, "rope_scaling")
    _require(t.get("sliding_window") is None, "sliding_window")
    text = TextConfig(
        _bounded(t, "hidden_size", 16384), _integer(t, "intermediate_size"),
        _bounded(t, "num_attention_heads", 128), _bounded(t, "num_key_value_heads", 128),
        _bounded(t, "head_dim", 512), _bounded(t, "num_hidden_layers", 128),
        _bounded(t, "vocab_size", 1_000_000), _bounded(t, "max_position_embeddings", 32768),
        _positive(t, "rms_norm_eps"), _positive(t, "rope_theta"),
    )
    _require(text.num_attention_heads % text.num_key_value_heads == 0, "num_key_value_heads")
    _require(text.head_dim % 2 == 0, "head_dim")
    half = text.head_dim // 2
    exponents = np.arange(half, dtype=np.float32) / np.float32(half)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        frequencies = np.float32(1) / np.power(np.float32(text.rope_theta), exponents)
        angles = np.float32(text.max_position_embeddings - 1) * frequencies
    _require(bool(np.all(np.isfinite(angles))), "rope_theta position angles")

    _require(v.get("model_type") == "qianfan_ocr_vision", "vision_config.model_type")
    _require(v.get("norm_type", "layer_norm") == "layer_norm", "norm_type")
    _require(v.get("hidden_act", "gelu") == model.get("projector_hidden_act", "gelu") == "gelu",
             "vision or projector activation")
    _require(v.get("num_channels", 3) == 3, "num_channels")
    _require(v.get("qkv_bias", True) is True, "qkv_bias")
    _require(v.get("attention_bias", True) is True, "vision attention_bias")
    _require(v.get("use_qk_norm", False) is False, "use_qk_norm")
    _require(v.get("use_mean_pooling", True) is True, "use_mean_pooling")
    _require(v.get("use_absolute_position_embeddings", True) is True, "use_absolute_position_embeddings")
    vision = VisionConfig(
        _bounded(v, "image_size", 1024), _integer(v, "patch_size"), _integer(v, "hidden_size"),
        _integer(v, "intermediate_size"), _integer(v, "num_attention_heads"), _bounded(v, "num_hidden_layers", 128),
        _positive(v, "layer_norm_eps"),
    )
    _require(vision.image_size % (2 * vision.patch_size) == 0, "image_size")
    _require(vision.hidden_size % vision.num_attention_heads == 0, "vision num_attention_heads")
    _require(image.get("image_processor_type") == "GotOcr2ImageProcessor", "image_processor_type")
    _require(image.get("size") == {"height": vision.image_size, "width": vision.image_size}, "image size")
    _require(image.get("resample") == 3 and image.get("rescale_factor") == 1 / 255, "bicubic image rescaling")
    for key in ("do_convert_rgb", "do_resize", "do_rescale", "do_normalize"):
        _require(image.get(key, True) is True, key)
    min_tiles, max_tiles = _integer(image, "min_patches"), _integer(image, "max_patches")
    _require(min_tiles <= max_tiles <= 12, "image tile limits")
    image_config = ImageConfig(min_tiles, max_tiles, _channels(image, "image_mean"),
                               _channels(image, "image_std"))
    pixel_max = np.float32(255)
    shift = pixel_max * np.asarray(image_config.mean, dtype=np.float32)
    scale = pixel_max * np.asarray(image_config.std, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        endpoints = np.stack((-shift, pixel_max - shift)) / scale
    _require(bool(np.all(np.isfinite(endpoints))), "image normalization range")
    _require(_integer(processor, "image_seq_length") == vision.image_tokens, "image_seq_length")
    for key, token in zip(("start_image_token", "context_image_token", "end_image_token"), IMAGE_TOKENS, strict=True):
        _require(processor.get(key) == token, key)

    image_token = _integer(model, "image_token_id", 0)
    eos = generation.get("eos_token_id", model.get("eos_token_id"))
    if type(eos) is int:
        eos = [eos]
    _require(isinstance(eos, list) and bool(eos) and all(
        type(token) is int and 0 <= token < text.vocab_size for token in eos
    ), "eos_token_id")
    _require(len(eos) == len(set(eos)), "duplicate eos_token_id")
    _require(image_token < text.vocab_size and image_token not in eos, "image_token_id")
    return QianfanOcrConfig(text, vision, image_config, image_token, tuple(eos))


def _parse_json(serialized: str, name: str) -> dict:
    def unique(pairs):
        data = {}
        for key, value in pairs:
            if key in data:
                raise ValueError(f"qianfan_ocr {name} has duplicate key {key!r}")
            data[key] = value
        return data

    data = json.loads(serialized, object_pairs_hook=unique)
    _require(isinstance(data, dict), name)
    return data


def load_config(model_dir: Path) -> QianfanOcrConfig:
    return parse_config(*(_parse_json((model_dir / name).read_text(encoding="utf-8"), name) for name in (
        "config.json", "preprocessor_config.json", "processor_config.json", "generation_config.json",
    )))


def validate_tokenizer(path: Path, config: QianfanOcrConfig) -> tuple[bytes, Tokenizer]:
    payload = path.read_bytes()
    serialized = payload.decode("utf-8")
    data = _parse_json(serialized, path.name)
    model = data.get("model")
    _require(isinstance(model, dict), "tokenizer model")
    vocab = model.get("vocab")
    entries = data.get("added_tokens")
    _require(isinstance(vocab, dict) and isinstance(entries, list), "tokenizer vocabulary")
    ids, added = set(), {}
    for token in vocab.values():
        _require(type(token) is int and 0 <= token < min(config.text.vocab_size, len(vocab))
                 and token not in ids, "tokenizer vocabulary id")
        ids.add(token)
    _require(len(entries) <= 2048, "tokenizer added token count")
    for entry in entries:
        _require(isinstance(entry, dict), "tokenizer added token")
        token, content = entry.get("id"), entry.get("content")
        _require(type(token) is int and 0 <= token < config.text.vocab_size and token not in ids,
                 "tokenizer added token id")
        _require(isinstance(content, str) and bool(content) and content not in added and content not in vocab,
                 "tokenizer added token content")
        added[content] = token
        ids.add(token)
    _require(added.get(IMAGE_TOKENS[1]) == config.image_token_id, "tokenizer context token")
    _require(set(IMAGE_TOKENS) <= added.keys(), "tokenizer image delimiters")
    _require(set(config.eos_token_ids) <= ids, "tokenizer stop tokens")
    _require(ids == set(range(len(ids))), "tokenizer contiguous id inventory")
    literal = {*range(33, 127), *range(161, 173), *range(174, 256)}
    extra = iter(range(256, 512))
    alphabet = {chr(byte if byte in literal else next(extra)) for byte in range(256)}
    _require(alphabet <= vocab.keys() and all(token and alphabet.issuperset(token) for token in vocab),
             "tokenizer byte alphabet")
    _require(all(type(entry.get("special")) is bool and all(entry.get(flag) is False for flag in (
        "single_word", "lstrip", "rstrip", "normalized",
    )) for entry in entries), "tokenizer added token flags")
    _require(data.get("version") == "1.0" and data.get("normalizer") == {"type": "NFC"},
             "tokenizer version or normalizer")
    pre = data.get("pre_tokenizer")
    split = {"type": "Split", "pattern": {"Regex": _SPLIT}, "behavior": "Isolated", "invert": False}
    _require(isinstance(pre, dict) and pre.get("type") == "Sequence", "tokenizer pre-tokenizer")
    parts = pre.get("pretokenizers")
    _require(isinstance(parts, list) and len(parts) == 2 and parts[0] == split
             and isinstance(parts[1], dict) and parts[1].get("type") == "ByteLevel"
             and parts[1].get("use_regex") is False and parts[1].get("add_prefix_space") is False,
             "tokenizer pre-tokenizer steps")
    decoder, post = data.get("decoder"), data.get("post_processor")
    _require(isinstance(decoder, dict) and decoder.get("type") == "ByteLevel"
             and isinstance(post, dict) and post.get("type") == "ByteLevel"
             and post.get("add_prefix_space") is False, "tokenizer decoder or postprocessor")
    _require(data.get("padding") is None and data.get("truncation") is None, "tokenizer padding or truncation")
    _require(model.get("type") == "BPE" and model.get("dropout") is None and model.get("unk_token") is None
             and all(model.get(key, False) is False for key in ("byte_fallback", "ignore_merges", "fuse_unk"))
             and all(model.get(key) in ("", None) for key in ("continuing_subword_prefix", "end_of_word_suffix")),
             "tokenizer BPE model")
    merges = model.get("merges")
    _require(isinstance(merges, list), "tokenizer BPE merge list")
    pairs = bool(merges) and isinstance(merges[0], list)
    seen = set()
    for merge in merges:
        if isinstance(merge, str) and merge.startswith("#version "):
            continue
        _require(isinstance(merge, list if pairs else str), "tokenizer BPE merge representation")
        parts = merge if pairs else merge.split(" ")
        _require(len(parts) == 2 and all(isinstance(part, str) and part in vocab for part in parts),
                 "tokenizer BPE merge pair")
        pair = tuple(parts)
        _require(pair not in seen, "duplicate BPE merge")
        _require("".join(pair) in vocab, "tokenizer BPE merge result")
        seen.add(pair)

    from tokenizers import Tokenizer

    try:
        tokenizer = Tokenizer.from_str(serialized)
    except Exception as error:
        raise ValueError("qianfan_ocr tokenizer vocabulary or merges cannot be loaded") from error
    return payload, tokenizer


def weight_shapes(config: QianfanOcrConfig) -> dict[str, tuple[int, ...]]:
    t, v = config.text, config.vision
    hidden, q, kv = t.hidden_size, t.num_attention_heads * t.head_dim, t.num_key_value_heads * t.head_dim
    vision_hidden, patch = v.hidden_size, v.patch_size
    shapes = {
        "language_model.model.embed_tokens.weight": (t.vocab_size, hidden),
        "language_model.lm_head.weight": (t.vocab_size, hidden),
        "language_model.model.norm.weight": (hidden,),
        "vision_model.embeddings.patch_embedding.weight": (vision_hidden, 3, patch, patch),
        "vision_model.embeddings.patch_embedding.bias": (vision_hidden,),
        "vision_model.embeddings.class_embedding": (1, 1, vision_hidden),
        "vision_model.embeddings.position_embedding": (1, (v.image_size // patch) ** 2 + 1, vision_hidden),
        "mlp1.0.weight": (4 * vision_hidden,),
        "mlp1.0.bias": (4 * vision_hidden,),
        "mlp1.1.weight": (hidden, 4 * vision_hidden),
        "mlp1.1.bias": (hidden,),
        "mlp1.3.weight": (hidden, hidden),
        "mlp1.3.bias": (hidden,),
    }
    text_layer = {
        "input_layernorm.weight": (hidden,),
        "post_attention_layernorm.weight": (hidden,),
        "self_attn.q_proj.weight": (q, hidden),
        "self_attn.k_proj.weight": (kv, hidden),
        "self_attn.v_proj.weight": (kv, hidden),
        "self_attn.o_proj.weight": (hidden, q),
        "self_attn.q_norm.weight": (t.head_dim,),
        "self_attn.k_norm.weight": (t.head_dim,),
        "mlp.gate_proj.weight": (t.intermediate_size, hidden),
        "mlp.up_proj.weight": (t.intermediate_size, hidden),
        "mlp.down_proj.weight": (hidden, t.intermediate_size),
    }
    for layer in range(t.num_hidden_layers):
        shapes.update({f"language_model.model.layers.{layer}.{name}": shape
                       for name, shape in text_layer.items()})
    vision_layer = {
        "attn.qkv.weight": (3 * vision_hidden, vision_hidden),
        "attn.qkv.bias": (3 * vision_hidden,),
        "attn.proj.weight": (vision_hidden, vision_hidden),
        "attn.proj.bias": (vision_hidden,),
        "norm1.weight": (vision_hidden,),
        "norm1.bias": (vision_hidden,),
        "norm2.weight": (vision_hidden,),
        "norm2.bias": (vision_hidden,),
        "mlp.fc1.weight": (v.intermediate_size, vision_hidden),
        "mlp.fc1.bias": (v.intermediate_size,),
        "mlp.fc2.weight": (vision_hidden, v.intermediate_size),
        "mlp.fc2.bias": (vision_hidden,),
        "ls1": (vision_hidden,),
        "ls2": (vision_hidden,),
    }
    for layer in range(v.num_hidden_layers):
        shapes.update({f"vision_model.encoder.layers.{layer}.{name}": shape
                       for name, shape in vision_layer.items()})
    return shapes


class Checkpoint(ExitStack):
    """An indexed collection of mapped CPU tensors, closed with the build scope."""

    def open(self, model_dir: Path) -> None:
        from safetensors import safe_open

        self._owners = {}
        paths = sorted(model_dir.glob("*.safetensors"))
        _require(bool(paths), "weight shards")
        for path in paths:
            reader = self.enter_context(safe_open(path, framework="pt", device="cpu"))
            for key in reader.keys():
                if key in self._owners:
                    raise ValueError(f"qianfan_ocr weight appears in multiple shards: {key}")
                self._owners[key] = reader

    def raw(self, key: str):
        try:
            owner = self._owners[key]
        except KeyError as error:
            raise ValueError(f"qianfan_ocr checkpoint lacks {key}") from error
        tensor = owner.get_tensor(key)
        if str(tensor.dtype) != "torch.bfloat16":
            raise ValueError(f"qianfan_ocr expected BF16 {key}, found {tensor.dtype}")
        return tensor

    def get(self, key: str):
        return self.raw(key).float().numpy()

    def validate(self, config: QianfanOcrConfig) -> None:
        for key, expected in weight_shapes(config).items():
            reader = self._owners.get(key)
            if reader is None:
                raise ValueError(f"qianfan_ocr checkpoint lacks {key}")
            stored = reader.get_slice(key)
            shape = tuple(stored.get_shape())
            if shape != expected or stored.get_dtype() != "BF16":
                raise ValueError(f"qianfan_ocr {key} expects BF16 {expected}, got {stored.get_dtype()} {shape}")
