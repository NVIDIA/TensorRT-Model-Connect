# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a d1 checkpoint must be for this family, checked before anything is built (standard library only).

Every configuration value the runtime reproduces is checked, every checkpoint tensor is checked
against the configuration before it is read, the tokenizer must be the one the native tokenizer
implements, and the checkpoint's release Python layout and entrypoints are verified statically.
"""

import ast
import json
import math
import struct
from pathlib import Path

from families.d1.support import RELEASE_FILES

WEIGHTS = "model.safetensors"

# Expected top-level entrypoints of the reviewed LiquidAI/d1-3B revision
# (05b80faf55536582ad5ffb2da7456f6a653acf71). Family modules must not use content hashes
# (tools/tests/test_architecture.py); the builder never executes these files and tests only
# load the pinned checkpoint snapshot offline.
RELEASE_ENTRYPOINTS = {
    "modeling_d1.py": ("D1Model",),
    "runner.py": ("SystemOne",),
    "prompt.py": ("as_question", "readout_ids"),
}

IMAGE_PROCESSOR = {
    "data_format": "channels_first",
    "do_image_splitting": True,
    "do_normalize": True,
    "do_pad": True,
    "do_rescale": True,
    "do_resize": True,
    "downsample_factor": 2,
    "encoder_patch_size": 16,
    "image_mean": [0.5, 0.5, 0.5],
    "image_processor_type": "Lfm2VlImageProcessor",
    "image_std": [0.5, 0.5, 0.5],
    "max_image_tokens": 256,
    "max_num_patches": 1024,
    "max_pixels_tolerance": 2.0,
    "max_tiles": 10,
    "min_image_tokens": 64,
    "min_tiles": 2,
    "resample": 3,
    "rescale_factor": 1 / 255,
    "return_row_col_info": True,
    "size": {"height": 512, "width": 512},
    "tile_size": 512,
    "use_thumbnail": True,
}

MAX_ROPE_THETA = 1e12
# The bounds runtime.json is checked against when a bundle loads (runtime/decision.cpp).
MAX_WIDTH = 1 << 16
MAX_HEADS = 1024
MAX_VOCABULARY = 1 << 24
MAX_POSITION_SIDE = 1024
MAX_VISION_LAYERS = 256
# The native tokenizer implements exactly this pre-tokenizer.
SPLIT_REGEX = (r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]|\s+(?!\S)|\s")
# Sequence length the engine profiles are tuned for (at most the build's maximum).
OPTIMUM_SEQUENCE = 512

SPECIAL_TOKENS = ("<|startoftext|>", "<|im_start|>", "<|im_end|>", "<image>", "<|image_start|>",
                  "<|image_end|>", "<|img_thumbnail|>")


def _require(condition, message):
    if not condition:
        raise ValueError(f"unsupported d1 checkpoint: {message}")


def _exact(value, expected, name):
    _require(type(value) is type(expected) and value == expected, f"{name} must be {expected!r}")


def _positive_int(value, name):
    _require(type(value) is int and value > 0, f"{name} must be a positive integer")
    return value


def _bounded_int(value, name, limit):
    """A positive integer no larger than what the runtime's load check accepts."""
    value = _positive_int(value, name)
    _require(value <= limit, f"{name} must be at most {limit}")
    return value


def _finite_positive(value, name):
    _require(type(value) in (int, float) and math.isfinite(value) and value > 0,
             f"{name} must be a positive finite number")
    return float(value)


# The engines hold normalization epsilons as float32 constants: keep them normal and finite there.
FLOAT32_SMALLEST_NORMAL = 2.0**-126
FLOAT32_LARGEST = (2.0 - 2.0**-23) * 2.0**127


def _float32_epsilon(value, name):
    value = _finite_positive(value, name)
    _require(FLOAT32_SMALLEST_NORMAL <= value <= FLOAT32_LARGEST,
             f"{name} must be a normal float32 number")
    return value


def _read_json(path):
    def unique(pairs):
        keys = [key for key, _ in pairs]
        _require(len(keys) == len(set(keys)), f"{path.name} repeats a key")
        return dict(pairs)

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def check_rope_theta(theta):
    """The runtime stores theta in float32: keep it, its inverse frequencies and every angle finite."""
    theta = _finite_positive(theta, "rope_theta")
    _require(1.0 < theta <= MAX_ROPE_THETA, f"rope_theta must lie in (1, {MAX_ROPE_THETA:g}]")
    return theta


def text_settings(text):
    _exact(text.get("model_type"), "lfm2", "text_config.model_type")
    _exact(text.get("architectures"), ["Lfm2ForCausalLM"], "text_config.architectures")
    width = _bounded_int(text.get("hidden_size"), "hidden_size", MAX_WIDTH)
    for alias in ("block_dim", "conv_dim"):
        _exact(text.get(alias), width, alias)
    layers = _positive_int(text.get("num_hidden_layers"), "num_hidden_layers")
    kinds = text.get("layer_types")
    _require(isinstance(kinds, list) and len(kinds) == layers and set(kinds) <= {"conv", "full_attention"}
             and "conv" in kinds and "full_attention" in kinds, "layer_types must mix conv and full_attention")
    attention = [i for i, kind in enumerate(kinds) if kind == "full_attention"]
    _require(text.get("full_attn_idxs") in (None, attention), "full_attn_idxs disagrees with layer_types")
    heads = _bounded_int(text.get("num_attention_heads"), "num_attention_heads", MAX_HEADS)
    _exact(text.get("num_heads"), heads, "num_heads")
    kv_heads = _positive_int(text.get("num_key_value_heads"), "num_key_value_heads")
    _require(width % heads == 0 and heads % kv_heads == 0 and (width // heads) % 2 == 0,
             "attention heads must divide the width and the key/value heads")
    _require(math.frexp((width // heads) ** -0.5)[0] == 0.5,
             "decoder head_dim must have an exact power-of-two attention scale")
    if "head_dim" in text:
        _exact(text["head_dim"], width // heads, "head_dim")
    ffn = _positive_int(text.get("intermediate_size"), "intermediate_size")
    if "block_ff_dim" in text:
        _exact(text["block_ff_dim"], ffn, "block_ff_dim")
    _exact(text.get("block_auto_adjust_ff_dim"), False, "block_auto_adjust_ff_dim")
    _exact(text.get("block_use_swiglu"), True, "block_use_swiglu")
    _exact(text.get("conv_bias"), False, "conv_bias")
    _exact(text.get("use_pos_enc"), True, "use_pos_enc")
    _exact(text.get("tie_word_embeddings"), True, "text_config.tie_word_embeddings")
    if "tie_embedding" in text:
        _exact(text["tie_embedding"], True, "text_config.tie_embedding")
    _require(text.get("output_softcap") in (None, 0.0, 0), "output_softcap is not supported")
    taps = _positive_int(text.get("conv_L_cache"), "conv_L_cache")
    eps = _float32_epsilon(text.get("norm_eps"), "norm_eps")
    _exact(text.get("block_norm_eps"), text.get("norm_eps"), "block_norm_eps")
    rope = text.get("rope_parameters")
    _require(isinstance(rope, dict) and set(rope) == {"rope_type", "rope_theta"} and rope["rope_type"] == "default",
             "only default rope_parameters are supported")
    theta = check_rope_theta(rope["rope_theta"])
    vocab = _bounded_int(text.get("vocab_size"), "vocab_size", MAX_VOCABULARY)
    context = _positive_int(text.get("max_position_embeddings"), "max_position_embeddings")
    return {"hidden_size": width, "num_hidden_layers": layers, "layer_types": kinds,
            "num_attention_heads": heads, "num_key_value_heads": kv_heads, "intermediate_size": ffn,
            "conv_L_cache": taps, "norm_eps": eps, "rope_theta": theta, "vocab_size": vocab,
            "max_position_embeddings": context}


def vision_settings(vision):
    _exact(vision.get("model_type"), "siglip2_vision_model", "vision_config.model_type")
    _exact(vision.get("hidden_act"), "gelu_pytorch_tanh", "vision_config.hidden_act")
    _exact(vision.get("vision_use_head"), False, "vision_use_head")
    _exact(vision.get("num_channels"), 3, "num_channels")
    _exact(vision.get("patch_size"), 16, "vision_config.patch_size")
    _require(vision.get("attention_dropout") in (0, 0.0), "attention_dropout must be 0")
    width = _bounded_int(vision.get("hidden_size"), "vision hidden_size", MAX_WIDTH)
    heads = _positive_int(vision.get("num_attention_heads"), "vision num_attention_heads")
    _require(width % heads == 0, "vision heads must divide the width")
    patches = _positive_int(vision.get("num_patches"), "num_patches")
    side = math.isqrt(patches)
    _require(side * side == patches and side <= MAX_POSITION_SIDE, "num_patches must be a square of side <= 1024")
    return {"hidden_size": width, "num_attention_heads": heads, "num_hidden_layers":
            _bounded_int(vision.get("num_hidden_layers"), "vision num_hidden_layers", MAX_VISION_LAYERS),
            "intermediate_size": _positive_int(vision.get("intermediate_size"), "vision intermediate_size"),
            "layer_norm_eps": _float32_epsilon(vision.get("layer_norm_eps"), "layer_norm_eps"),
            "num_channels": 3, "patch_size": 16, "num_patches": patches, "position_side": side}


def expected_tensors(text, vision, projector_width):
    width, vwidth = text["hidden_size"], vision["hidden_size"]
    dim = width // text["num_attention_heads"]
    shapes = {
        "model.language_model.embed_tokens.weight": (text["vocab_size"], width),
        "model.language_model.embedding_norm.weight": (width,),
        "model.multi_modal_projector.linear_1.weight": (projector_width, 4 * vwidth),
        "model.multi_modal_projector.linear_1.bias": (projector_width,),
        "model.multi_modal_projector.linear_2.weight": (width, projector_width),
        "model.multi_modal_projector.linear_2.bias": (width,),
        "model.vision_tower.vision_model.embeddings.patch_embedding.weight": (vwidth, 3 * 16 * 16),
        "model.vision_tower.vision_model.embeddings.patch_embedding.bias": (vwidth,),
        "model.vision_tower.vision_model.embeddings.position_embedding.weight": (vision["num_patches"], vwidth),
        "model.vision_tower.vision_model.post_layernorm.weight": (vwidth,),
        "model.vision_tower.vision_model.post_layernorm.bias": (vwidth,),
    }
    for i, kind in enumerate(text["layer_types"]):
        p = f"model.language_model.layers.{i}."
        shapes[p + "operator_norm.weight"] = (width,)
        shapes[p + "ffn_norm.weight"] = (width,)
        shapes[p + "feed_forward.w1.weight"] = (text["intermediate_size"], width)
        shapes[p + "feed_forward.w3.weight"] = (text["intermediate_size"], width)
        shapes[p + "feed_forward.w2.weight"] = (width, text["intermediate_size"])
        if kind == "conv":
            shapes[p + "conv.conv.weight"] = (width, 1, text["conv_L_cache"])
            shapes[p + "conv.in_proj.weight"] = (3 * width, width)
            shapes[p + "conv.out_proj.weight"] = (width, width)
        else:
            kv = text["num_key_value_heads"] * dim
            shapes[p + "self_attn.q_proj.weight"] = (width, width)
            shapes[p + "self_attn.k_proj.weight"] = (kv, width)
            shapes[p + "self_attn.v_proj.weight"] = (kv, width)
            shapes[p + "self_attn.out_proj.weight"] = (width, width)
            shapes[p + "self_attn.q_layernorm.weight"] = (dim,)
            shapes[p + "self_attn.k_layernorm.weight"] = (dim,)
    for i in range(vision["num_hidden_layers"]):
        p = f"model.vision_tower.vision_model.encoder.layers.{i}."
        for name in ("layer_norm1", "layer_norm2"):
            shapes[p + name + ".weight"] = (vwidth,)
            shapes[p + name + ".bias"] = (vwidth,)
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            shapes[p + "self_attn." + name + ".weight"] = (vwidth, vwidth)
            shapes[p + "self_attn." + name + ".bias"] = (vwidth,)
        shapes[p + "mlp.fc1.weight"] = (vision["intermediate_size"], vwidth)
        shapes[p + "mlp.fc1.bias"] = (vision["intermediate_size"],)
        shapes[p + "mlp.fc2.weight"] = (vwidth, vision["intermediate_size"])
        shapes[p + "mlp.fc2.bias"] = (vwidth,)
    return shapes


def check_tensors(path, expected):
    """Compare the safetensors header with the configuration before any tensor is read."""
    def unique(pairs):
        keys = [key for key, _ in pairs]
        _require(len(keys) == len(set(keys)), "model.safetensors header repeats a key")
        return dict(pairs)

    with open(path, "rb") as source:
        size_bytes = source.read(8)
        _require(len(size_bytes) == 8, "model.safetensors is truncated")
        (length,) = struct.unpack("<Q", size_bytes)
        _require(0 < length <= 100 << 20, "model.safetensors header length is invalid")
        header = json.loads(source.read(length), object_pairs_hook=unique)
    _require(isinstance(header, dict), "model.safetensors header must be a JSON object")
    header.pop("__metadata__", None)
    _require(set(header) == set(expected),
             "checkpoint tensors differ from the configuration: "
             f"missing {sorted(set(expected) - set(header))[:4]}, extra {sorted(set(header) - set(expected))[:4]}")
    for name, shape in expected.items():
        info = header[name]
        raw_shape = info.get("shape") if isinstance(info, dict) else None
        _require(
            isinstance(info, dict)
            and info.get("dtype") == "BF16"
            and isinstance(raw_shape, list)
            and all(type(dim) is int for dim in raw_shape)
            and tuple(raw_shape) == shape,
            f"{name} must be BF16 {shape}, not {info.get('dtype') if isinstance(info, dict) else type(info).__name__} {raw_shape}",
        )


def image_settings(processor):
    image = processor.get("image_processor")
    _require(isinstance(image, dict) and set(image) == set(IMAGE_PROCESSOR),
             "processor_config.json image_processor fields differ from the release")
    for key, value in IMAGE_PROCESSOR.items():
        if isinstance(value, float):
            _require(type(image[key]) is float and abs(image[key] - value) <= 1e-15 * abs(value), f"{key} must be {value}")
        else:
            _exact(image[key], value, f"image_processor.{key}")
    _exact(processor.get("processor_class"), "Lfm2VlProcessor", "processor_class")
    low, high = image["min_tiles"], image["max_tiles"]
    # The processor's own ranking of tile grids (columns, rows), kept in its order.
    ratios = [(w, h) for n in range(low, high + 1) for w in range(1, n + 1) for h in range(1, n + 1)
              if low <= w * h <= high]
    grids = sorted(set(ratios), key=lambda x: x[0] * x[1])
    return {"patch_size": 16, "downsample": 2, "tile_size": 512, "min_image_tokens": 64,
            "max_image_tokens": 256, "max_patches": 1024, "max_pixels_tolerance": 2.0,
            "cap_pixels": 1024 * 1024, "grids": [list(grid) for grid in grids]}


def check_release(root):
    """Verify the checkpoint's auto_map, Python file set, and top-level AST entrypoints.

    Returns a mapping of filename to raw bytes read once from disk.
    """
    root = Path(root)
    _require(root.is_dir(), "checkpoint path must be a directory")
    config = _read_json(root / "config.json")
    _exact(config.get("auto_map"), {"AutoModel": "modeling_d1.D1Model"}, "auto_map")
    py_files = {path.name for path in root.glob("*.py")}
    _require(py_files == set(RELEASE_FILES),
             "checkpoint Python files differ from the reviewed release")
    sources = {}
    for name in sorted(RELEASE_FILES):
        path = root / name
        _require(path.is_file(), f"{name} is missing or not a regular file")
        sources[name] = path.read_bytes()
    for name, symbols in RELEASE_ENTRYPOINTS.items():
        tree = ast.parse(sources[name].decode("utf-8"), filename=name)
        defined = {
            node.name for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for symbol in symbols:
            _require(symbol in defined, f"{name} lacks expected entrypoint {symbol}")
    return sources


def checkpoint_settings(root):
    root = Path(root)
    config = _read_json(root / "config.json")
    _exact(config.get("model_type"), "lfm2_vl", "model_type")
    _exact(config.get("architectures"), ["Lfm2VlForConditionalGeneration"], "architectures")
    _exact(config.get("auto_map"), {"AutoModel": "modeling_d1.D1Model"}, "auto_map")
    _exact(config.get("tie_word_embeddings"), True, "tie_word_embeddings")
    _exact(config.get("downsample_factor"), 2, "downsample_factor")
    _exact(config.get("projector_use_layernorm"), False, "projector_use_layernorm")
    _exact(config.get("projector_bias"), True, "projector_bias")
    _exact(config.get("projector_hidden_act"), "gelu", "projector_hidden_act")
    _exact(config.get("use_image_special_tokens"), True, "use_image_special_tokens")
    projector_width = _positive_int(config.get("projector_hidden_size"), "projector_hidden_size")
    text = text_settings(config.get("text_config") or {})
    vision = vision_settings(config.get("vision_config") or {})
    image = image_settings(_read_json(root / "processor_config.json"))
    check_release(root)
    added = check_tokenizer(_read_json(root / "tokenizer.json"), text["vocab_size"])
    tiles = {f"<|img_row_{row}_col_{column}|>" for columns, rows in image["grids"]
             for row in range(1, rows + 1) for column in range(1, columns + 1)}
    for token in sorted(set(SPECIAL_TOKENS) | tiles):
        _require(token in added, f"tokenizer lacks the added token {token}")
    _exact(config.get("image_token_id"), added["<image>"], "image_token_id")
    tokenizer_config = _read_json(root / "tokenizer_config.json")
    _exact(tokenizer_config.get("bos_token"), "<|startoftext|>", "bos_token")
    check_tensors(root / WEIGHTS, expected_tensors(text, vision, projector_width))
    return text, vision, image, projector_width, added["<image>"]


def _byte_alphabet():
    """GPT-2's byte-to-character table."""
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = iter(range(256, 512))
    return [chr(byte) if byte in printable else chr(next(extra)) for byte in range(256)]


def check_tokenizer(tokenizer, vocab_size):
    """The byte-level BPE contract the native tokenizer implements; returns the added tokens' ids."""
    _require(isinstance(tokenizer, dict), "tokenizer.json must be an object")
    for name in ("normalizer", "truncation"):
        _require(tokenizer.get(name, "absent") is None, f"tokenizer.json {name} must be null")
    padding = tokenizer.get("padding", "absent")
    _require(
        padding is None or (
            isinstance(padding, dict)
            and set(padding) == {"strategy", "direction", "pad_to_multiple_of", "pad_id", "pad_type_id", "pad_token"}
            and padding["strategy"] == "BatchLongest"
            and padding["direction"] in ("Left", "Right")
            and padding["pad_to_multiple_of"] is None
            and type(padding["pad_id"]) is int and 0 <= padding["pad_id"] <= 0xFFFFFFFF
            and type(padding["pad_type_id"]) is int and 0 <= padding["pad_type_id"] <= 0xFFFFFFFF
            and isinstance(padding["pad_token"], str)
        ),
        "tokenizer.json padding must be null or BatchLongest without a multiple",
    )
    byte_level_keys = {"type", "add_prefix_space", "trim_offsets", "use_regex"}
    post = tokenizer.get("post_processor", "absent")
    _require(
        post is None or (
            isinstance(post, dict)
            and set(post) == byte_level_keys
            and post["type"] == "ByteLevel"
            and all(type(post[k]) is bool for k in ("add_prefix_space", "trim_offsets", "use_regex"))
        ),
        "tokenizer.json post_processor must be null or ByteLevel",
    )
    pre = tokenizer.get("pre_tokenizer")
    parts = pre.get("pretokenizers") if isinstance(pre, dict) else None
    _require(isinstance(pre, dict) and pre.get("type") == "Sequence" and isinstance(parts, list) and len(parts) == 2,
             "pre_tokenizer must be Sequence[Split, ByteLevel]")
    split, byte_level = parts
    _require(isinstance(split, dict) and split.get("type") == "Split" and split.get("behavior") == "Isolated"
             and split.get("invert") is False and split.get("pattern") == {"Regex": SPLIT_REGEX},
             "the Split pre-tokenizer differs from the one the runtime implements")
    _require(
        isinstance(byte_level, dict)
        and set(byte_level) == byte_level_keys
        and byte_level["type"] == "ByteLevel"
        and byte_level["add_prefix_space"] is False
        and byte_level["use_regex"] is False
        and type(byte_level["trim_offsets"]) is bool,
        "the ByteLevel pre-tokenizer options differ from the ones the runtime implements",
    )
    model = tokenizer.get("model")
    _require(isinstance(model, dict) and model.get("type") == "BPE", "tokenizer model must be BPE")
    for name in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"):
        _require(name in model and model[name] is None, f"BPE {name} must be null")
    for name, value in (("fuse_unk", False), ("byte_fallback", False), ("ignore_merges", True)):
        _require(model.get(name) is value, f"BPE {name} must be {value}")
    vocab = model.get("vocab")
    _require(isinstance(vocab, dict) and vocab, "BPE vocab must be a non-empty object")
    ids = list(vocab.values())
    _require(all(type(i) is int for i in ids) and sorted(ids) == list(range(len(ids))),
             "vocabulary ids must be 0..N-1, each once")
    _require(all(symbol in vocab for symbol in _byte_alphabet()), "the vocabulary lacks a byte-level symbol")
    pairs = set()
    merges = model.get("merges")
    _require(isinstance(merges, list), "BPE merges must be a list")
    merge_kind = None
    for rule in merges:
        if isinstance(rule, str):
            _require(merge_kind in (None, "str"), "BPE merges must not mix string and array rules")
            merge_kind = "str"
            pair = rule.split(" ")
            _require(len(pair) == 2, "a merge rule must name exactly one pair")
        else:
            _require(isinstance(rule, list) and len(rule) == 2 and all(isinstance(x, str) for x in rule),
                     "a merge rule must name exactly one pair")
            _require(merge_kind in (None, "list"), "BPE merges must not mix string and array rules")
            merge_kind = "list"
            pair = rule
        left, right = pair
        _require(left in vocab and right in vocab and left + right in vocab,
                 "a merge rule names a symbol outside the vocabulary")
        _require((left, right) not in pairs, "a merge rule repeats a pair")
        pairs.add((left, right))
    added, used, next_id = {}, set(ids), len(vocab)
    entries = tokenizer.get("added_tokens")
    _require(isinstance(entries, list), "added_tokens must be a list")
    for entry in entries:
        _require(isinstance(entry, dict), "an added token must be an object")
        content, token_id = entry.get("content"), entry.get("id")
        _require(isinstance(content, str) and content and type(token_id) is int and token_id >= 0,
                 "an added token needs non-empty content and an id")
        for option in ("single_word", "lstrip", "rstrip", "normalized"):
            _require(entry.get(option) is False, f"unsupported added-token option {option}")
        _require(content not in added, f"the added token {content} is listed twice")
        if content in vocab:
            _require(vocab[content] == token_id, "an added token's id disagrees with the vocabulary")
        else:
            # The reference numbers new added tokens consecutively after the vocabulary.
            _require(token_id == next_id, "an added token's id differs from the reference numbering")
            used.add(token_id)
            next_id += 1
        added[content] = token_id
    _require(max(used) < vocab_size, "the tokenizer produces ids beyond the embedding table")
    return added


def runtime_config(text, vision, image, image_token, max_sequence_length):
    """runtime.json: what the native runtime reproduces, checked again when the bundle loads."""
    return {
        "precision": "bf16",
        "max_sequence_length": max_sequence_length,
        "text": {key: text[key] for key in ("hidden_size", "num_attention_heads", "rope_theta", "vocab_size")},
        "vision": {"hidden_size": vision["hidden_size"], "position_side": vision["position_side"],
                   "patch_values": 3 * 16 * 16},
        "image": image,
        "image_token_id": image_token,
    }


def vision_profile(max_patches, width):
    """Crop sizes from one 2x2 token to the processor's patch budget."""
    optimum = (max_patches, 3 * 16 * 16)
    return {"patches": ((4, 3 * 16 * 16), optimum, optimum),
            "positions": ((4, width), (max_patches, width), (max_patches, width)),
            "unshuffle": ((4,), (max_patches,), (max_patches,))}


def backbone_profile(length, width, dim):
    """Prompts from one token to the build's maximum, tuned for OPTIMUM_SEQUENCE (never above it)."""
    optimum = min(OPTIMUM_SEQUENCE, length)
    return {"hidden_states": ((1, width), (optimum, width), (length, width)),
            "rope_cos": ((1, 1, dim), (optimum, 1, dim), (length, 1, dim)),
            "rope_sin": ((1, 1, dim), (optimum, 1, dim), (length, 1, dim)),
            "last_index": ((1,), (1,), (1,))}
