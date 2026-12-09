# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration and F32 safetensors for the all-experts FlexOlmo decoder."""

from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open


def _object(data, name, *, parse_int=int):
    def unique_object(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate key {key!r} in {name}")
            result[key] = value
        return result

    result = json.loads(data, object_pairs_hook=unique_object, parse_int=parse_int)
    if not isinstance(result, dict):
        raise ValueError(f"{name} must contain a JSON object")
    return result


def read_object(path):
    return _object(path.read_text(encoding="utf-8"), path.name)


TOKENIZER_SPLIT = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"


def bytelevel_symbols():
    next_symbol = 256
    for value in range(256):
        if 33 <= value <= 126 or 161 <= value <= 172 or 174 <= value <= 255:
            yield chr(value)
        else:
            yield chr(next_symbol)
            next_symbol += 1


def _tokenizer_int(text):
    if text == "-0":
        raise ValueError("negative zero is not a valid tokenizer integer")
    if not math.isfinite(float(text)):
        raise ValueError("invalid JSON for the native tokenizer")
    return int(text)


def read_tokenizer(path, config):
    with path.open("rb") as source:
        payload = source.read((16 << 20) + 1)
    if not payload or len(payload) > 16 << 20 or b"\0" in payload:
        raise ValueError("invalid FlexOlmo tokenizer size or contents")
    try:
        document = _object(payload.decode("utf-8"), "tokenizer.json", parse_int=_tokenizer_int)
        # Python accepts non-finite numbers and lone surrogates in JSON that
        # the native parser rejects, including in otherwise unused fields.
        try:
            json.dumps(document, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except ValueError as error:
            raise ValueError("invalid JSON for the native tokenizer") from error
        _validate_tokenizer(document, config)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"invalid FlexOlmo tokenizer: {error}") from error
    return payload


def _validate_tokenizer(document, config):
    if document.get("version", "1.0") != "1.0":
        raise ValueError("unsupported tokenizer version")
    if any(document[key] is not None for key in ("normalizer", "post_processor", "truncation", "padding")):
        raise ValueError("unsupported preprocessing")
    if document["decoder"]["type"] != "ByteLevel":
        raise ValueError("unsupported decoder")
    pre = document["pre_tokenizer"]
    if pre["type"] != "Sequence" or not isinstance(pre["pretokenizers"], list) or len(pre["pretokenizers"]) != 2:
        raise ValueError("expected Split followed by ByteLevel")
    split, bytelevel = pre["pretokenizers"]
    if (split["type"] != "Split" or split["pattern"]["Regex"] != TOKENIZER_SPLIT
        or split["behavior"] != "Removed" or split["invert"] is not True
        or bytelevel["type"] != "ByteLevel" or bytelevel["add_prefix_space"] is not False
        or bytelevel["use_regex"] is not False):
        raise ValueError("unsupported pre-tokenizer settings")

    model = document["model"]
    if (model["type"] != "BPE" or model["dropout"] is not None or model["unk_token"] is not None
        or model["continuing_subword_prefix"] != "" or model["end_of_word_suffix"] != ""
        or any(model[flag] is not False for flag in ("byte_fallback", "ignore_merges", "fuse_unk"))):
        raise ValueError("unsupported BPE settings")
    vocab = model["vocab"]
    if not isinstance(vocab, dict) or len(vocab) > config.vocab:
        raise ValueError("invalid vocabulary size")
    alphabet = set(bytelevel_symbols())
    if not alphabet.issubset(vocab) or any(not token or set(token) - alphabet for token in vocab):
        raise ValueError("invalid ByteLevel vocabulary")
    ids = set()
    for token_id in vocab.values():
        _integer(token_id, "tokenizer ID", 0, config.vocab - 1)
        if token_id in ids:
            raise ValueError("duplicate vocabulary ID")
        ids.add(token_id)
    if config.bos not in ids or config.eos not in ids:
        raise ValueError("BOS or EOS is missing from the vocabulary")

    merges = model["merges"]
    if not isinstance(merges, list) or len(merges) > config.vocab:
        raise ValueError("invalid number of BPE merges")
    pairs = set()
    for pair in merges:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid BPE merge")
        left, right = pair
        if left not in vocab or right not in vocab or left + right not in vocab or (left, right) in pairs:
            raise ValueError("invalid or duplicate BPE merge")
        pairs.add((left, right))

    # Added tokens are matched directly on the UTF-8 input. The model's entries
    # for them contain the ByteLevel encodings of those same bytes.
    encoder = dict(enumerate(bytelevel_symbols()))
    added = document["added_tokens"]
    if not isinstance(added, list) or len(added) > 256:
        raise ValueError("invalid number of added tokens")
    seen = set()
    for entry in added:
        content = entry["content"]
        raw = content.encode("utf-8")
        token_id = _integer(entry["id"], "added token ID", 0, config.vocab - 1)
        if (not 0 < len(raw) <= 128 or content in seen or type(entry["special"]) is not bool
            or any(entry[flag] is not False for flag in ("single_word", "lstrip", "rstrip", "normalized"))
            or vocab.get("".join(encoder[byte] for byte in raw)) != token_id):
            raise ValueError("invalid or duplicate added token")
        seen.add(content)


def _integer(value, key, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"FlexOlmo {key} must be an integer in [{low}, {high}]")
    return value


def _positive_float(value, key):
    if (type(value) not in (int, float)
        or not float(np.finfo(np.float32).tiny) <= value <= float(np.finfo(np.float32).max)
        or not math.isfinite(value)):
        raise ValueError(f"FlexOlmo {key} must be positive and normal in FP32")
    return float(value)


@dataclass(frozen=True)
class Config:
    width: int
    inner: int
    layers: int
    heads: int
    dim: int
    experts: int
    vocab: int
    max_positions: int
    bos: int
    eos: int
    epsilon: float
    theta: float

    @classmethod
    def from_metadata(cls, values):
        if (values.get("model_type") != "flex_olmo" or
                values.get("architectures") != ["FlexOlmoForCausalLM"]):
            raise ValueError("expected FlexOlmoForCausalLM checkpoint metadata")

        def positive(key, default):
            return _integer(values.get(key, default), key, 1, default)

        width = positive("hidden_size", 4096)
        heads = positive("num_attention_heads", 32)
        dim = width // heads
        kv_heads = values.get("num_key_value_heads")
        if kv_heads is None:
            kv_heads = heads
        kv_heads = _integer(kv_heads, "num_key_value_heads", 1, 32)
        if width % heads or dim % 2 or kv_heads != heads:
            raise ValueError("FlexOlmo requires equal query and KV heads with even rotary widths")
        if "head_dim" in values and positive("head_dim", width) != dim:
            raise ValueError("unsupported FlexOlmo head_dim")
        experts = positive("num_experts", 7)
        if _integer(values.get("num_experts_per_tok", 5), "num_experts_per_tok", 1, 7) != experts:
            raise ValueError("FlexOlmo requires every expert to be active")
        for key in ("attention_bias", "tie_word_embeddings", "norm_topk_prob"):
            if values.get(key, False) is not False:
                raise ValueError(f"unsupported FlexOlmo {key}")
        if values.get("hidden_act", "silu") != "silu":
            raise ValueError("FlexOlmo requires SiLU activation")
        for key in ("rope_scaling", "rope_parameters", "sliding_window"):
            if values.get(key) is not None:
                raise ValueError(f"unsupported FlexOlmo {key}")
        vocab = positive("vocab_size", 100352)
        return cls(
            width=width,
            inner=positive("intermediate_size", 11008),
            layers=positive("num_hidden_layers", 32),
            heads=heads,
            dim=dim,
            experts=experts,
            vocab=vocab,
            max_positions=positive("max_position_embeddings", 4096),
            bos=_integer(values.get("bos_token_id"), "bos_token_id", 0, vocab - 1),
            eos=_integer(values.get("eos_token_id", 100257), "eos_token_id", 0, vocab - 1),
            epsilon=_positive_float(values.get("rms_norm_eps", 1e-6), "rms_norm_eps"),
            theta=_positive_float(values.get("rope_theta", 500000), "rope_theta"),
        )


def tensor_shapes(config):
    width, inner = config.width, config.inner
    shapes = {
        "model.embed_tokens.weight": (config.vocab, width),
        "model.norm.weight": (width,),
        "lm_head.weight": (config.vocab, width),
    }
    for layer in range(config.layers):
        prefix = f"model.layers.{layer}."
        for norm in ("post_attention_layernorm", "post_feedforward_layernorm",
                     "self_attn.q_norm", "self_attn.k_norm"):
            shapes[prefix + norm + ".weight"] = (width,)
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[prefix + "self_attn." + projection + ".weight"] = (width, width)
        shapes[prefix + "mlp.gate.weight"] = (config.experts, width)
        for expert in range(config.experts):
            name = prefix + f"mlp.experts.{expert}."
            shapes[name + "gate_proj.weight"] = (inner, width)
            shapes[name + "up_proj.weight"] = (inner, width)
            shapes[name + "down_proj.weight"] = (width, inner)
    return shapes


class Weights:
    """Check shard headers once, then materialize individual tensors on demand."""

    def __init__(self, root, config):
        self.root = root
        self.shapes = tensor_shapes(config)
        self.stack = ExitStack()

    def __enter__(self):
        index = self.root / "model.safetensors.index.json"
        mapping = read_object(index).get("weight_map") if index.is_file() else None
        if index.is_file():
            if not isinstance(mapping, dict) or mapping.keys() != self.shapes.keys():
                raise ValueError("FlexOlmo safetensors index does not match the checkpoint topology")
            if any(type(name) is not str or Path(name).name != name or not name.endswith(".safetensors")
                   for name in mapping.values()):
                raise ValueError("FlexOlmo safetensors index requires local shard filenames")
            shards = set(mapping.values())
        else:
            shards = {"model.safetensors"}
        with ExitStack() as stack:
            self.readers = {
                name: stack.enter_context(safe_open(self.root / name, framework="np"))
                for name in sorted(shards)
            }
            actual = {}
            for shard, reader in self.readers.items():
                for key in reader.keys():
                    if key in actual:
                        raise ValueError(f"duplicate FlexOlmo tensor {key!r}")
                    actual[key] = shard
            if actual.keys() != self.shapes.keys() or (mapping is not None and mapping != actual):
                raise ValueError("FlexOlmo safetensors headers do not match the tensor index")
            self.mapping = actual
            for name, shape in self.shapes.items():
                info = self.readers[actual[name]].get_slice(name)
                if info.get_dtype() != "F32" or tuple(info.get_shape()) != shape:
                    raise ValueError(f"invalid FlexOlmo tensor {name!r}: expected F32 with shape {shape}")
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def __getitem__(self, name):
        result = self.readers[self.mapping[name]].get_tensor(name)
        if not np.isfinite(result).all():
            raise ValueError(f"non-finite FlexOlmo checkpoint tensor {name!r}")
        return result
