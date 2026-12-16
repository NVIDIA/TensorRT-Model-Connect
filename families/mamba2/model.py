# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the native FP32 single-token Mamba-2 decoder."""

from dataclasses import dataclass
import json
import math
import struct
from pathlib import Path


@dataclass(frozen=True)
class WhiffConfig:
    width: int
    heads: int
    head_dim: int
    groups: int
    state: int
    kernel: int
    layers: int
    vocab: int
    capacity: int
    eos: int
    epsilon: float
    dt_min: float
    dt_max: float

    @property
    def inner(self):
        return self.heads * self.head_dim

    @property
    def conv_width(self):
        return self.inner + 2 * self.groups * self.state

    @classmethod
    def from_checkpoint(cls, data, sequence_length):
        if data.get("model_type") != "mamba2" or data.get("architectures") != ["Mamba2ForCausalLM"]:
            raise ValueError("Mamba-2 requires the standalone Mamba2ForCausalLM architecture")
        required = {
            "dtype": "float32",
            "hidden_act": "silu",
            "rms_norm": True,
            "use_bias": False,
            "use_conv_bias": True,
            "tie_word_embeddings": False,
        }
        for key, expected in required.items():
            value = data.get(key, expected)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"Mamba-2 requires {key}={expected!r}")

        def integer(key, low, high, default):
            value = data.get(key, default)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Mamba-2 invalid integer field {key}")
            return value

        width = integer("hidden_size", 1, 4096, 4096)
        heads = integer("num_heads", 1, 128, 128)
        head_dim = integer("head_dim", 1, 256, 64)
        groups = integer("n_groups", 1, heads, 8)
        expand = integer("expand", 1, 4, 2)
        if width * expand != heads * head_dim or heads % groups:
            raise ValueError("Mamba-2 inconsistent grouped SSM geometry")
        state = integer("state_size", 1, 256, 128)
        kernel = integer("conv_kernel", 2, 16, 4)
        layers = integer("num_hidden_layers", 1, 128, 64)
        inner = heads * head_dim
        conv_width = inner + 2 * groups * state
        if layers * (inner * state + conv_width * kernel) > 32 << 20:
            raise ValueError("Mamba-2 state exceeds the runtime memory limit")
        vocab = integer("vocab_size", 2, 262144, 32768)
        eos = integer("eos_token_id", 0, vocab - 1, 2)
        maximum = integer("max_position_embeddings", 2, 65536, 65536)
        capacity = min(512, maximum) if sequence_length is None else sequence_length
        if type(capacity) is not int or not 2 <= capacity <= maximum:
            raise ValueError("Mamba-2 sequence capacity is outside the checkpoint limit")
        epsilon = data.get("layer_norm_epsilon", 1e-5)
        if type(epsilon) not in (float, int) or not 0 < epsilon <= 1:
            raise ValueError("Mamba-2 invalid normalization epsilon")
        bounds = data.get("time_step_limit", (0.0, math.inf))
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("Mamba-2 invalid time step limits")
        lo, hi = bounds
        if hi == {"__float__": "Infinity"}:
            hi = math.inf
        if type(lo) not in (float, int) or type(hi) not in (float, int) or not 0 <= lo < hi:
            raise ValueError("Mamba-2 invalid time step limits")

        def fp32(value):
            try:
                return struct.unpack("<f", struct.pack("<f", value))[0]
            except (OverflowError, struct.error):
                raise ValueError("Mamba-2 configuration scalar exceeds FP32 range") from None

        fp32_min_normal = float.fromhex("0x1p-126")
        if fp32(epsilon) < fp32_min_normal:
            raise ValueError("Mamba-2 normalization epsilon underflows FP32")
        low, high = fp32(lo), fp32(hi)
        if (lo > 0 and low < fp32_min_normal) or high < fp32_min_normal:
            raise ValueError("Mamba-2 time step limit underflows FP32")
        if not low < high:
            raise ValueError("Mamba-2 time step limits overlap in FP32")
        return cls(
            width,
            heads,
            head_dim,
            groups,
            state,
            kernel,
            layers,
            vocab,
            capacity,
            eos,
            epsilon,
            lo,
            hi,
        )

    def state_shapes(self):
        return {"conv": (self.conv_width, self.kernel), "ssm": (self.inner, self.state)}

    def weight_shapes(self):
        shapes = {
            "backbone.embeddings.weight": (self.vocab, self.width),
            "backbone.norm_f.weight": (self.width,),
            "lm_head.weight": (self.vocab, self.width),
        }
        mixer_shapes = {
            "in_proj.weight": (self.inner + self.conv_width + self.heads, self.width),
            "out_proj.weight": (self.width, self.inner),
            "conv1d.weight": (self.conv_width, 1, self.kernel),
            "conv1d.bias": (self.conv_width,),
            "norm.weight": (self.inner,),
            "dt_bias": (self.heads,),
            "A_log": (self.heads,),
            "D": (self.heads,),
        }
        for layer in range(self.layers):
            prefix = f"backbone.layers.{layer}"
            shapes[f"{prefix}.norm.weight"] = (self.width,)
            shapes.update((f"{prefix}.mixer.{name}", shape) for name, shape in mixer_shapes.items())
        return shapes


def load_weights(path, config):
    import numpy as np
    from safetensors import safe_open

    weights = {}
    with safe_open(path, framework="numpy") as source:
        expected = config.weight_shapes()
        if set(source.keys()) != expected.keys():
            raise ValueError("Mamba-2 checkpoint tensor inventory does not match its configuration")
        for name, shape in expected.items():
            metadata = source.get_slice(name)
            if tuple(metadata.get_shape()) != shape or metadata.get_dtype() != "F32":
                raise ValueError(f"Mamba-2 invalid FP32 checkpoint tensor {name}")
            array = source.get_tensor(name)
            if not np.isfinite(array).all():
                raise ValueError(f"Mamba-2 nonfinite checkpoint tensor {name}")
            if name.endswith(".A_log") and np.any(
                array.astype(np.float64) > math.log(np.finfo(np.float32).max)
            ):
                raise ValueError(f"Mamba-2 decay constant overflows FP32 for {name}")
            weights[name] = array
    return weights


def stop_ids(data, default, vocab):
    values = data.get("eos_token_id", default)
    if type(values) is int:
        values = [values]
    if (
        not isinstance(values, list)
        or not 0 < len(values) <= 128
        or any(type(value) is not int or not 0 <= value < vocab for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("Mamba-2 generation config contains invalid stop IDs")
    return values


def read_json(file, raw=None):
    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"Duplicate Mamba-2 JSON field in {file.name}")
        return obj

    def reject_constant(value):
        raise ValueError(f"Nonfinite Mamba-2 JSON literal {value} in {file.name}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            reject_constant(value)
        return number

    data = json.loads(
        file.read_text(encoding="utf-8") if raw is None else raw.decode("utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {file.name}")
    return data


def validate_vocab_tables(model, added_tokens, vocab_limit, stops):
    if not isinstance(model, dict) or not isinstance(model.get("vocab"), dict):
        raise ValueError("Mamba-2 tokenizer requires an object vocabulary")
    if not isinstance(model.get("merges"), list):
        raise ValueError("Mamba-2 tokenizer requires a list of BPE merges")
    if not isinstance(added_tokens, list) or any(
        not isinstance(item, dict) for item in added_tokens
    ):
        raise ValueError("Mamba-2 tokenizer requires a list of added token objects")
    vocab = model["vocab"]
    if any(
        not isinstance(token, str) or not token or type(value) is not int
        for token, value in vocab.items()
    ):
        raise ValueError("Invalid Mamba-2 base BPE vocabulary")
    base_ids = set(vocab.values())
    if base_ids != set(range(len(vocab))):
        raise ValueError("Invalid Mamba-2 base BPE vocabulary")
    seen_merges = set()
    for pair in model["merges"]:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(s, str) for s in pair)
        ):
            raise ValueError("Mamba-2 requires BPE merges encoded as pairs")
        left, right = pair
        key = (left, right)
        if key in seen_merges or not all(piece in vocab for piece in (left, right, left + right)):
            raise ValueError("Invalid or duplicate Mamba-2 BPE merge")
        seen_merges.add(key)
    seen_added = set()
    next_id = len(vocab)
    for item in added_tokens:
        content = item.get("content")
        token_id = item.get("id")
        if (
            not isinstance(content, str)
            or not content
            or content in seen_added
            or type(token_id) is not int
            or token_id != vocab.get(content, next_id)
            or any(item.get(flag) is not False for flag in ("lstrip", "single_word", "normalized"))
            or any(type(item.get(flag)) is not bool for flag in ("rstrip", "special"))
        ):
            raise ValueError("Invalid or duplicate Mamba-2 added token")
        seen_added.add(content)
        if content not in vocab:
            next_id += 1
    if next_id > vocab_limit or any(stop >= next_id for stop in stops):
        raise ValueError("Mamba-2 tokenizer IDs are incompatible with the checkpoint or stop IDs")


def strict_json_equal(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


TOKENIZER_LIMIT = 64 << 20


def validated_tokenizer(path, vocab, stops):
    with path.open("rb") as source:
        raw = source.read(TOKENIZER_LIMIT + 1)
    if not 0 < len(raw) <= TOKENIZER_LIMIT:
        raise ValueError("Invalid Mamba-2 tokenizer file size")
    data = read_json(path, raw)
    normalizers = [
        {"type": "Prepend", "prepend": "▁"},
        {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
    ]
    decoders = [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
        {"type": "Strip", "content": " ", "start": 1, "stop": 0},
    ]
    sequence_a = {"Sequence": {"id": "A", "type_id": 0}}
    sequence_b = {"Sequence": {"id": "B", "type_id": 1}}
    expected = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "pre_tokenizer": None,
        "normalizer": {"type": "Sequence", "normalizers": normalizers},
        "decoder": {"type": "Sequence", "decoders": decoders},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [sequence_a],
            "pair": [sequence_a, sequence_b],
            "special_tokens": {},
        },
    }
    properties = {
        "type": "BPE",
        "dropout": None,
        "unk_token": "<unk>",
        "continuing_subword_prefix": None,
        "end_of_word_suffix": None,
        "byte_fallback": True,
        "fuse_unk": True,
        "ignore_merges": False,
    }
    model = data.get("model")
    validate_vocab_tables(model, data.get("added_tokens"), vocab, stops)
    if (
        any(
            key not in data or not strict_json_equal(data[key], val)
            for key, val in expected.items()
        )
        or any(
            key not in model or type(model[key]) is not type(val) or model[key] != val
            for key, val in properties.items()
        )
        or any(f"<0x{i:02X}>" not in model["vocab"] for i in range(256))
    ):
        raise ValueError("Mamba-2 tokenizer uses an unsupported layout")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(payload) > TOKENIZER_LIMIT:
        raise ValueError("Serialized Mamba-2 tokenizer exceeds bundle size limit")
    return payload


def build(request, writer):
    if (request.task, request.backend, request.precision) != ("text_continuation", "trt", "fp32"):
        raise ValueError("Mamba-2 requires text_continuation with the TensorRT backend and FP32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mamba2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mamba2 does not support max_prefill_tokens")
    for field, actual, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("fp32_layers", request.fp32_layers, ()),
        ("graph_transform", request.graph_transform, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
    ):
        if actual != default:
            raise ValueError(f"Mamba-2 does not support {field}")
    if request.quantization not in (None, "none"):
        raise ValueError("Mamba-2 does not support quantization")

    from .graph import compile_engine

    root = Path(request.model_dir)
    data = read_json(root / "config.json")
    cfg = WhiffConfig.from_checkpoint(data, request.max_sequence_length)
    stops = stop_ids(read_json(root / "generation_config.json"), cfg.eos, cfg.vocab)
    tokenizer = validated_tokenizer(root / "tokenizer.json", cfg.vocab, stops)
    weights = load_weights(root / "model.safetensors", cfg)
    plan = compile_engine(cfg, weights, request.verbose)
    writer.set_header(family="mamba2", task=request.task, backend=request.backend)
    writer.add_bytes("decoder.plan", plan)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "schema": 1,
            "layers": cfg.layers,
            "conv_width": cfg.conv_width,
            "kernel": cfg.kernel,
            "inner": cfg.inner,
            "state": cfg.state,
            "vocab": cfg.vocab,
            "capacity": cfg.capacity,
            "eos": stops,
        },
    )
