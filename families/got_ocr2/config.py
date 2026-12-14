# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The published GOT-OCR 2.0 vision and language configuration."""

import json
import math


VISION = {
    "hidden_size": 768, "output_channels": 256, "num_hidden_layers": 12,
    "num_attention_heads": 12, "num_channels": 3, "image_size": 1024,
    "patch_size": 16, "hidden_act": "gelu", "layer_norm_eps": 1e-6,
    "qkv_bias": True, "use_abs_pos": True, "use_rel_pos": True,
    "window_size": 14, "global_attn_indexes": [2, 5, 8, 11], "mlp_dim": 3072,
}
TEXT = {
    "hidden_size": 1024, "intermediate_size": 2816, "num_attention_heads": 16,
    "num_key_value_heads": 16, "num_hidden_layers": 24, "head_dim": 64,
    "vocab_size": 151860, "rms_norm_eps": 1e-6, "hidden_act": "silu",
    "rope_theta": 1_000_000.0, "max_position_embeddings": 32768,
    "tie_word_embeddings": True, "use_sliding_window": False,
}
IMAGE_SIZE = VISION["image_size"]
IMAGE_TOKENS = (IMAGE_SIZE // VISION["patch_size"] // 4) ** 2
MAX_CAPACITY = 4096
CHART_MODEL_TYPE = "pp_chart2table"
CHART_VISION_EPSILON = 1e-5


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"GOT-OCR 2.0 configuration repeats {key}")
        result[key] = value
    return result


def read_config(path):
    """Read a JSON object and reject duplicated property names."""
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
    if not isinstance(value, dict):
        raise ValueError(f"GOT-OCR 2.0 requires a JSON object in {path.name}")
    return value


def _same(value, expected):
    if type(expected) is list:
        return type(value) is list and len(value) == len(expected) and all(
            _same(item, wanted) for item, wanted in zip(value, expected, strict=True)
        )
    if type(expected) is float:
        return type(value) in (int, float) and value == expected
    return type(value) is type(expected) and value == expected


def _check(config, fixed):
    if not isinstance(config, dict):
        raise ValueError("GOT-OCR 2.0 requires a configuration object")
    for name, expected in fixed.items():
        if name in config and not _same(config[name], expected):
            raise ValueError(f"GOT-OCR 2.0 has an incompatible {name}")


def model_config(config):
    """Validate checkpoint options that affect the supported native graphs."""
    model_type = config.get("model_type")
    if model_type not in ("got_ocr2", CHART_MODEL_TYPE):
        raise ValueError("Unsupported GOT-OCR family model_type")
    chart = model_type == CHART_MODEL_TYPE
    if chart and config.get("tie_word_embeddings") is not True:
        raise ValueError("PP-Chart2Table requires tie_word_embeddings=true")
    _check(config, {"tie_word_embeddings": True, "image_token_index": 151859})
    if "image_seq_length" in config and not any(_same(config["image_seq_length"], length)
                                                for length in (576, IMAGE_TOKENS)):
        raise ValueError("GOT-OCR 2.0 has unsupported image sequence metadata")
    text = config.get("text_config")
    if text is not None:
        _check(text, {**TEXT, "model_type": "qwen2", "rope_scaling": None, "use_cache": True,
                      "layer_types": ["full_attention"] * TEXT["num_hidden_layers"]})
        rope = text.get("rope_parameters")
        _check(rope if rope is not None else {},
               {"type": "default", "rope_type": "default", "rope_theta": TEXT["rope_theta"]})
        if "rope_theta" not in text and (rope is None or "rope_theta" not in rope):
            raise ValueError("GOT-OCR 2.0 requires an explicit RoPE base for a Qwen2 text override")
        explicit_dimensions = {
            "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
            "num_hidden_layers", "vocab_size", "tie_word_embeddings",
        }
        if chart:
            explicit_dimensions.remove("tie_word_embeddings")
        if explicit_dimensions - text.keys():
            raise ValueError("GOT-OCR 2.0 requires explicit Qwen2 dimensions and tied embeddings")
    vision = config.get("vision_config", {})
    epsilon = CHART_VISION_EPSILON if chart else VISION["layer_norm_eps"]
    _check(vision, {**VISION, "layer_norm_eps": epsilon})
    if chart and "layer_norm_eps" not in vision:
        raise ValueError("PP-Chart2Table requires explicit vision layer_norm_eps")
    if vision.get("model_type", "") not in ("", "got_ocr2_vision", f"{model_type}_vision"):
        raise ValueError("GOT-OCR 2.0 requires the GOT vision tower")
    return {"image_token_id": 151859, "image_tokens": IMAGE_TOKENS,
            "model_type": model_type, "vision_epsilon": epsilon}


def processor_config(config, *, chart=False):
    """Accept the fixed RGB bicubic input and bounded normalization constants."""
    fixed = {"do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True, "resample": 3}
    if not isinstance(config, dict):
        raise ValueError("GOT-OCR 2.0 requires an image processor object")
    if chart:
        fixed = {**fixed, "image_mode": "RGB"}
    required = fixed.keys() - {"do_convert_rgb"} if chart else fixed.keys()
    if not required <= config.keys() or config.get("size") != {"width": IMAGE_SIZE, "height": IMAGE_SIZE}:
        raise ValueError("GOT-OCR 2.0 requires the 1024x1024 image processor")
    _check(config, {**fixed, "crop_to_patches": False})
    _check(config["size"], {"width": IMAGE_SIZE, "height": IMAGE_SIZE})
    mean, std, factor = (config.get(key) for key in ("image_mean", "image_std", "rescale_factor"))
    for channels, low, high in ((mean, 0.0, 1.0), (std, 1e-4, 1.0)):
        if not isinstance(channels, list) or len(channels) != 3 or any(
            type(x) not in (int, float) or not low <= x <= high for x in channels
        ):
            raise ValueError("GOT-OCR 2.0 image normalization is outside the supported range")
    if type(factor) not in (int, float) or not 0 < factor <= 1 or not math.isclose(factor, 1 / 255, rel_tol=1e-8):
        raise ValueError("GOT-OCR 2.0 requires byte-range image rescaling")
    return {"image_mean": mean, "image_std": std, "rescale_factor": factor}


def generation_config(config, *, chart=False):
    """Validate that the checkpoint requests the runtime's fixed greedy policy."""
    token = 151643
    supported = {
        "_from_model_config": True, "bos_token_id": token, "eos_token_id": token, "pad_token_id": token,
        "do_sample": False, "num_beams": 1, "use_cache": True,
    }
    if chart:
        supported.update(eos_token_id=151645, max_new_tokens=2048)
        if config.get("eos_token_id") != 151645 or config.get("max_new_tokens") != 2048:
            raise ValueError("PP-Chart2Table requires its checkpoint stop token and generation limit")
    extra = config.keys() - supported.keys() - {"transformers_version"}
    if extra:
        raise ValueError(f"GOT-OCR 2.0 has unsupported generation options {sorted(extra)}")
    if "transformers_version" in config and (not isinstance(config["transformers_version"], str)
                                             or not config["transformers_version"]):
        raise ValueError("GOT-OCR 2.0 generation configuration has an invalid Transformers version")
    _check(config, supported)


def tokenizer_config(config, vocabulary_size, *, chart=False):
    """Validate the layout consumed by the native ByteLevel output decoder."""
    model, decoder, added = (config.get(key) for key in ("model", "decoder", "added_tokens"))
    if not isinstance(model, dict) or model.get("type") != "BPE" or not isinstance(decoder, dict):
        raise ValueError("GOT-OCR 2.0 requires a BPE ByteLevel tokenizer")
    vocab = model.get("vocab")
    if decoder.get("type") != "ByteLevel" or not isinstance(vocab, dict) or not isinstance(added, list):
        raise ValueError("GOT-OCR 2.0 requires a BPE ByteLevel tokenizer")
    size = len(vocab)
    if size + len(added) != vocabulary_size:
        raise ValueError("GOT-OCR 2.0 requires the complete embedding vocabulary")
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    symbols = {chr(code) for code in (*direct, *range(256, 512 - len(direct)))}
    if (any(not token or not symbols.issuperset(token) or type(index) is not int for token, index in vocab.items())
            or set(vocab.values()) != set(range(size))):
        raise ValueError("GOT-OCR 2.0 ByteLevel symbols or base token IDs are invalid")
    seen = set()
    for token in added:
        if (not isinstance(token, dict) or type(token.get("special")) is not bool
                or (not chart and not token["special"])):
            raise ValueError("GOT-OCR family tokenizer has an incompatible added token")
        for key in ("id", "content"):
            if key not in token:
                raise ValueError(f"GOT-OCR 2.0 added token lacks {key}")
        index, content = token["id"], token["content"]
        if (type(index) is not int or not size <= index < vocabulary_size or index in seen
                or not isinstance(content, str) or not content):
            raise ValueError("GOT-OCR 2.0 added token ID or text is invalid")
        seen.add(index)
